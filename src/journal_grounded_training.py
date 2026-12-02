"""Train and evaluate explicit factual supervision for the neural journal."""

from __future__ import annotations

import re
from itertools import chain
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.color_training import STATES
from src.evaluate import read_jsonl
from src.experiment import read_json, write_json, write_jsonl
from src.journal_data import TASK_ID
from src.journal_grounding import (
    LIGHT_LIMIT,
    MAX_TOKENS,
    POSITION_LABELS,
    POSITIONS,
    RISKS,
    SLOTS,
    VEHICLE_LIMIT,
    VERSION,
    FactGrammar,
    GroundedJournalModel,
    fact_segments,
    grounded_network,
    object_features,
    object_geometry,
    object_prompt,
    objects_from_observation,
)
from src.journal_single_training import _digest, _training_rows
from src.traffic import _iou


def _matches(objects, references, *, kind, threshold):
    candidates = []
    for index, row in enumerate(objects):
        if row["kind"] != kind:
            continue
        for number, reference in enumerate(references):
            if kind == "vehicle" and row["class_name"] != reference["detected_class"]:
                continue
            overlap = _iou(row["normalized_box"], reference["normalized_box"])
            if overlap >= threshold:
                candidates.append((overlap, index, number))
    matches, used = {}, set()
    for _, index, number in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        if index not in matches and number not in used:
            matches[index] = number
            used.add(number)
    return matches


def aligned_targets(example: dict, objects: list[dict]) -> tuple[dict, dict, dict]:
    """Associate reference supervision with predicted object identities."""
    width, height = example["input_size"]
    normalized = [
        {
            **row,
            "normalized_box": [
                value / bound
                for value, bound in zip(
                    row["box"], (width, height, width, height), strict=True
                )
            ],
        }
        for row in objects
    ]
    signals = example["traffic_light_annotations"]
    vehicles = example["vehicle_annotations"]["entries"]
    light_matches = _matches(normalized, signals, kind="light", threshold=0.3)
    vehicle_matches = _matches(normalized, vehicles, kind="vehicle", threshold=0.5)
    labels = {
        key: np.full(SLOTS, -100, dtype=np.int64)
        for key in ("color", "position", "risk", "ahead")
    }
    facts = {"lights": [], "vehicles": []}
    reference_to_id = {
        vehicles[target]["vehicle_id"]: objects[index]["id"]
        for index, target in vehicle_matches.items()
    }
    diagnostics = {
        "unmatched_lights": 0,
        "unmatched_vehicles": 0,
        "unknown_light_inputs": 0,
    }
    for index, row in enumerate(objects):
        if row["kind"] == "light":
            reference = (
                signals[light_matches[index]] if index in light_matches else None
            )
            actual = reference["color"] if reference is not None else "unknown"
            if actual not in STATES:
                actual = "unknown"
            if reference is not None:
                labels["color"][index] = STATES.index(actual)
            else:
                diagnostics["unmatched_lights"] += 1
            predicted = row["color"]
            diagnostics["unknown_light_inputs"] += predicted == "unknown"
            if row["id"] <= LIGHT_LIMIT:
                facts["lights"].append(
                    {
                        "id": row["id"],
                        "color": actual if predicted == actual else "unknown",
                    }
                )
        else:
            reference = (
                vehicles[vehicle_matches[index]] if index in vehicle_matches else None
            )
            if reference is None:
                diagnostics["unmatched_vehicles"] += 1
                if row["id"] <= VEHICLE_LIMIT:
                    raise ValueError(
                        "Every journal vehicle needs aligned annotation supervision."
                    )
                continue
            position = POSITION_LABELS[reference["lane_label"]]
            risk = reference["risk_flag"] or "none"
            ahead = reference_to_id.get(reference["relative_ahead_of"], 0)
            if ahead >= row["id"] or ahead > VEHICLE_LIMIT:
                ahead = 0
            labels["position"][index] = POSITIONS.index(position)
            labels["risk"][index] = RISKS.index(risk)
            if row["id"] <= VEHICLE_LIMIT:
                labels["ahead"][index] = ahead
                facts["vehicles"].append(
                    {
                        "id": row["id"],
                        "position": position,
                        "risk": risk,
                        "ahead_of": ahead,
                    }
                )
    return facts, labels, diagnostics


def prepare_grounded_features(study, directory: Path, *, output_directory=None):
    import cv2

    from src.dtld_adapter import decode_observation
    from src.focused_workflow import _prepared
    from src.journal_fusion import load_image_encoder
    from src.nearby_map import NearbySettings, build_nearby_map
    from src.study_data import pixel_hash

    _prepared(study, directory)
    rows, _ = _training_rows(directory)
    target = output_directory or directory / "journal_grounded" / "data"
    if target.exists():
        raise ValueError("Use a new grounded feature directory.")
    source = directory / "journal_single" / "features"
    original = read_json(source / "metadata.json")
    expected = rows["train"] + rows["validation"]
    identities = read_jsonl(source / "inputs.jsonl")
    if (
        original["training_data_sha256"]
        != _digest(directory / "journal_training" / "metadata.json")
        or original["features_sha256"] != _digest(source / "features.npz")
        or original["inputs_sha256"] != _digest(source / "inputs.jsonl")
    ):
        raise ValueError("The original scene feature cache changed.")
    if identities != [
        {
            key: row[key]
            for key in ("observation_id", "sequence_id", "input_pixel_hash", "split")
        }
        for row in expected
    ]:
        raise ValueError(
            "Grounded examples must retain the original sequence membership."
        )
    torch.set_num_threads(6)
    torch.manual_seed(5037)
    encoder = load_image_encoder().to(memory_format=torch.channels_last)
    observations = study._inventory()
    annotation_profile = read_json(directory / "journal_annotations" / "metadata.json")
    map_settings = NearbySettings(**annotation_profile["profile"]["settings"])
    crops, geometry, masks, examples = [], [], [], []
    labels = {key: [] for key in ("color", "position", "risk", "ahead")}
    totals = {
        key: 0
        for key in ("unmatched_lights", "unmatched_vehicles", "unknown_light_inputs")
    }
    for index, example in enumerate(expected):
        example = {
            **example,
            "vehicle_annotations": build_nearby_map(
                example["detector_input"]["vehicles"],
                tuple(example["input_size"]),
                map_settings,
            ),
        }
        rgb = cv2.cvtColor(
            decode_observation(observations[example["observation_id"]]),
            cv2.COLOR_BGR2RGB,
        )
        if pixel_hash(rgb) != example["input_pixel_hash"]:
            raise ValueError("A grounded training image changed.")
        objects = objects_from_observation(example["detector_input"])
        facts, supervision, diagnostics = aligned_targets(example, objects)
        crops.append(
            object_features(
                encoder, rgb, objects, memory_format="channels_last"
            ).numpy()
        )
        geometry.append(object_geometry(objects, tuple(example["input_size"])))
        masks.append([1] * len(objects) + [0] * (SLOTS - len(objects)))
        for key, values in labels.items():
            values.append(supervision[key])
        for key in totals:
            totals[key] += diagnostics[key]
        examples.append(
            {
                **example,
                "objects": objects,
                "target_facts": facts,
                "target_text": " ".join(fact_segments(facts)),
            }
        )
        if (index + 1) % 25 == 0:
            print(f"Grounded object features {index + 1}/{len(expected)}.", flush=True)
    target.mkdir(parents=True)
    np.savez_compressed(
        target / "features.npz",
        crops=np.stack(crops),
        geometry=np.stack(geometry),
        object_mask=np.asarray(masks, dtype=np.int64),
        **{key: np.stack(value) for key, value in labels.items()},
    )
    for split in rows:
        write_jsonl(
            target / f"{split}.jsonl",
            [row for row in examples if row["split"] == split],
        )
    metadata = {
        "task_id": TASK_ID,
        "feature_version": VERSION,
        "source_training_metadata_sha256": _digest(
            directory / "journal_training" / "metadata.json"
        ),
        "scene_features_directory": str(source.resolve()),
        "scene_features_metadata_sha256": _digest(source / "metadata.json"),
        "features_sha256": _digest(target / "features.npz"),
        "datasets": {split: _digest(target / f"{split}.jsonl") for split in rows},
        "frame_counts": {split: len(value) for split, value in rows.items()},
        "alignment": totals,
        "geometry_filter": read_json(directory / "journal_training" / "metadata.json")[
            "geometry_filter"
        ],
        "supervision": "Signal boxes match DTLD references at IoU 0.3. Vehicle geometry annotations are regenerated offline from the exact filtered training detections using the existing annotation settings and matched at IoU 0.5. Unknown detector colors and conflicting reference colors have unknown journal targets. Missed signals remain in independent detection and color recall evaluation. No new manual traffic flow labels are introduced.",
        "meaning": "Whole images, object crops, raw coordinates, predicted classes and predicted colors are inputs. Object identity, color, position, proximity flag and relative order are training targets. Pilot and test inputs are excluded. Vehicle targets remain automatic and unverified.",
    }
    write_json(target / "metadata.json", metadata)
    return metadata


def _load_data(data: Path, *, allow_empty_validation=False):
    metadata = read_json(data / "metadata.json")
    if metadata.get("feature_version") != VERSION or metadata[
        "features_sha256"
    ] != _digest(data / "features.npz"):
        raise ValueError("The grounded feature cache changed.")
    rows = {}
    for split in ("train", "validation"):
        path = data / f"{split}.jsonl"
        if _digest(path) != metadata["datasets"][split]:
            raise ValueError("The grounded target dataset changed.")
        rows[split] = read_jsonl(path)
        if (
            not rows[split] and (split == "train" or not allow_empty_validation)
        ) or any(row["split"] != split for row in rows[split]):
            raise ValueError("Grounded training requires unchanged development splits.")
    if {row["sequence_id"] for row in rows["train"]} & {
        row["sequence_id"] for row in rows["validation"]
    }:
        raise ValueError("Grounded development sequences must be disjoint.")
    source = Path(metadata["scene_features_directory"])
    original = read_json(source / "metadata.json")
    if (
        _digest(source / "metadata.json") != metadata["scene_features_metadata_sha256"]
        or _digest(source / "features.npz") != original["features_sha256"]
    ):
        raise ValueError("The shared scene feature cache changed.")
    with np.load(source / "features.npz", allow_pickle=False) as archive:
        tensors = {"features": torch.from_numpy(archive["features"].copy())}
    with np.load(data / "features.npz", allow_pickle=False) as archive:
        tensors.update(
            {key: torch.from_numpy(archive[key].copy()) for key in archive.files}
        )
    if any(not torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError("Grounded features must be finite.")
    return rows, metadata, tensors


def train_grounded_journal(
    directory: Path,
    *,
    epochs=6,
    batch_size=8,
    max_steps=None,
    output_directory=None,
    data_directory=None,
    warm_start_directory=None,
    fixed_epochs=False,
    language_model=None,
):
    from src.focused_workflow import _ensure_unfrozen

    _ensure_unfrozen(directory)
    if (
        any(type(value) is not int or value < 1 for value in (epochs, batch_size))
        or max_steps is not None
        and (type(max_steps) is not int or max_steps < 1)
    ):
        raise ValueError("Grounded training counts must be positive integers.")
    if type(fixed_epochs) is not bool:
        raise ValueError("Fixed epoch selection must be a boolean.")
    data = data_directory or directory / "journal_grounded" / "data"
    rows, metadata, tensors = _load_data(data, allow_empty_validation=fixed_epochs)
    if fixed_epochs and rows["validation"]:
        raise ValueError("Fixed epoch fitting must not receive holdout observations.")
    output = output_directory or directory / "journal_grounded" / "model"
    warm_start = warm_start_directory or directory / "journal_single" / "model_decoder2"
    prior = read_json(warm_start / "model.json") if language_model is None else None
    if prior is not None and prior["weights_sha256"] != _digest(
        warm_start / "network.pt"
    ):
        raise ValueError("The warm start journal checkpoint changed.")
    configuration = {
        "data_metadata_sha256": _digest(data / "metadata.json"),
        "warm_start_weights_sha256": prior["weights_sha256"] if prior else None,
        "seed": 5037,
        "batch_size": batch_size,
        "learning_rate": 0.0003,
        "decoder_layers": 2,
        "fact_loss_weight": 1.0,
    }
    if fixed_epochs:
        configuration.update(selection_strategy="fixed_epochs", fixed_epochs=epochs)
    if language_model is not None:
        configuration["language_model"] = language_model
    if output.exists():
        saved = read_json(output / "model.json")
        if saved["configuration"] != configuration:
            raise ValueError("The grounded training configuration changed.")
        requested_steps = epochs * ((len(rows["train"]) + batch_size - 1) // batch_size)
        if saved.get("complete") and saved["completed_steps"] >= requested_steps:
            if saved["weights_sha256"] != _digest(output / "network.pt"):
                raise ValueError("The completed grounded journal weights changed.")
            return saved
        if not (output / "checkpoint.pt").is_file():
            raise ValueError(
                "This completed run has no optimizer checkpoint. Use a new output directory for additional training."
            )
    torch.set_num_threads(6)
    torch.manual_seed(configuration["seed"])
    network, tokenizer = (
        grounded_network(**language_model) if language_model else grounded_network()
    )
    initial = (
        torch.load(warm_start / "network.pt", map_location="cpu", weights_only=True)
        if prior is not None
        else {}
    )
    missing, unexpected = network.load_state_dict(initial, strict=False)
    if prior is not None and (
        unexpected
        or any(
            not name.startswith(
                (
                    "geometry_projection.",
                    "crop_projection.",
                    "object_positions",
                    "fact_heads.",
                )
            )
            for name in missing
        )
    ):
        raise ValueError(
            "The grounded model cannot reuse the existing journal weights."
        )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=configuration["learning_rate"]
    )
    completed, best_loss, history = 0, None if fixed_epochs else float("inf"), []
    if output.exists():
        saved = read_json(output / "model.json")
        if saved["configuration"] != configuration:
            raise ValueError("The grounded training configuration changed.")
        checkpoint = torch.load(
            output / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        network.load_state_dict(checkpoint["network"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        completed, best_loss = (
            checkpoint["completed_steps"],
            checkpoint["best_validation_loss"],
        )
        history = read_jsonl(output / "history.jsonl")
    examples = rows["train"] + rows["validation"]
    encoded = [tokenizer(object_prompt(row["objects"])).input_ids for row in examples]
    targets = [
        list(
            chain.from_iterable(
                tokenizer.encode(segment, add_special_tokens=False)
                for segment in fact_segments(row["target_facts"])
            )
        )
        + [tokenizer.eos_token_id]
        for row in examples
    ]
    if max(map(len, targets)) > MAX_TOKENS or max(map(len, encoded)) > 256:
        raise ValueError("A grounded example exceeds the declared token limits.")
    for example, target in zip(examples, targets, strict=True):
        grammar = FactGrammar(tokenizer, example["objects"])
        prefix = [tokenizer.pad_token_id]
        for token in target:
            if token not in grammar(0, torch.tensor(prefix)):
                raise ValueError(
                    "A training target violates the inference fact grammar."
                )
            prefix.append(token)
    count = len(rows["train"])
    per_epoch = (count + batch_size - 1) // batch_size
    total = epochs * per_epoch
    limit = min(total, completed + max_steps) if max_steps else total
    if completed >= limit:
        return read_json(output / "model.json")
    output.mkdir(parents=True, exist_ok=True)

    def batch(indices):
        inputs = tokenizer.pad(
            {"input_ids": [encoded[index] for index in indices]},
            padding=True,
            return_tensors="pt",
        )
        labels = tokenizer.pad(
            {"input_ids": [targets[index] for index in indices]},
            padding=True,
            return_tensors="pt",
        ).input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            **{
                key: tensors[key][indices]
                for key in ("features", "crops", "geometry", "object_mask")
            },
            "input_ids": inputs.input_ids,
            "attention_mask": inputs.attention_mask,
            "labels": labels,
            "fact_labels": {
                key: tensors[key][indices]
                for key in ("color", "position", "risk", "ahead")
            },
        }

    def validate():
        network.eval()
        losses = []
        correct = dict.fromkeys(("color", "position", "risk", "ahead"), 0)
        counts = correct.copy()
        with torch.no_grad():
            for offset in range(count, len(examples), batch_size):
                indices = list(range(offset, min(offset + batch_size, len(examples))))
                values = batch(indices)
                result = network(**values)
                losses.append((float(result.loss), len(indices)))
                for key, target in values["fact_labels"].items():
                    mask = target != -100
                    correct[key] += int(
                        ((result.fact_logits[key].argmax(-1) == target) & mask).sum()
                    )
                    counts[key] += int(mask.sum())
        return sum(loss * size for loss, size in losses) / sum(
            size for _, size in losses
        ), {key: correct[key] / counts[key] if counts[key] else None for key in correct}

    def save(loss, accuracy):
        nonlocal best_loss
        if fixed_epochs or loss < best_loss:
            best_loss = loss
            torch.save(network.state_dict(), output / "network.pt")
        torch.save(
            {
                "network": network.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "completed_steps": completed,
                "best_validation_loss": best_loss,
            },
            output / "checkpoint.pt",
        )
        history.append(
            {
                "completed_steps": completed,
                "epoch": completed / per_epoch,
                "validation_loss": loss,
                "auxiliary_fact_accuracy": accuracy,
            }
        )
        write_jsonl(output / "history.jsonl", history)
        profile = {
            "task_id": TASK_ID,
            "feature_version": VERSION,
            "configuration": configuration,
            "completed_steps": completed,
            "requested_epochs": epochs,
            "complete": completed >= total,
            "best_validation_loss": best_loss,
            "weights_sha256": _digest(output / "network.pt"),
            "supervision": metadata["supervision"],
            "meaning": "A learned structured journal decoder with auxiliary object fact losses. Positions, size flags and relative order are learned from unverified automatic targets. Color reporting is constrained to the existing predicted color or unknown. Traffic flow context review is deferred.",
            "parameters": sum(parameter.numel() for parameter in network.parameters()),
        }
        if language_model is not None:
            profile["language_model"] = language_model
        if fixed_epochs:
            profile["selection_strategy"] = (
                "Fixed epoch count. No holdout observations or review labels select weights."
            )
        write_json(output / "model.json", profile)

    for step in range(completed, limit):
        epoch, offset = divmod(step, per_epoch)
        order = torch.randperm(
            count,
            generator=torch.Generator().manual_seed(configuration["seed"] + epoch),
        ).tolist()
        values = batch(order[offset * batch_size : (offset + 1) * batch_size])
        network.train()
        optimizer.zero_grad(set_to_none=True)
        result = network(**values)
        if not torch.isfinite(result.loss):
            raise ValueError("Grounded training produced a nonfinite loss.")
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        completed = step + 1
        if completed % 10 == 0:
            print(
                f"Grounded journal step {completed}/{total}. Language {result.language_loss.item():.4f}. Facts {result.fact_loss.item():.4f}.",
                flush=True,
            )
        if completed % per_epoch == 0 or completed == limit:
            loss, accuracy = (None, {}) if fixed_epochs else validate()
            save(loss, accuracy)
            if fixed_epochs:
                print(
                    f"Grounded epoch {completed / per_epoch:.2f}. Fixed epoch fitting. Holdout excluded.",
                    flush=True,
                )
            else:
                print(
                    f"Grounded epoch {completed / per_epoch:.2f}. Validation loss {loss:.4f}. Fact accuracy {accuracy}.",
                    flush=True,
                )
    return read_json(output / "model.json")


def evaluate_grounded_journal(
    directory: Path, *, model_directory=None, output_directory=None
):
    data = directory / "journal_grounded" / "data"
    rows, _, tensors = _load_data(data)
    model = model_directory or directory / "journal_grounded" / "model"
    output = output_directory or directory / "journal_grounded" / "validation_cached"
    if output.exists():
        raise ValueError("Use a new grounded evaluation directory.")
    torch.set_num_threads(6)
    predictor = GroundedJournalModel(model)
    records = []
    for index, row in enumerate(rows["validation"], len(rows["train"])):
        result = predictor.generate_features(
            tensors["features"][index : index + 1],
            tensors["crops"][index : index + 1],
            tensors["geometry"][index : index + 1],
            tensors["object_mask"][index : index + 1],
            row["objects"],
            deadline_ns=perf_counter_ns() + 10_000_000_000,
        )
        record = {
            "observation_id": row["observation_id"],
            "sequence_id": row["sequence_id"],
            "input_pixel_hash": row["input_pixel_hash"],
            "target_facts": row["target_facts"],
            "generated_facts": (result.structured_output or {}).get("journal_facts"),
            "caption": result.caption,
            "raw_output": result.raw_output,
            "error": result.error,
        }
        records.append(record)
        if len(records) % 20 == 0:
            print(
                f"Grounded journal generation {len(records)}/{len(rows['validation'])}.",
                flush=True,
            )
    write_jsonl(output / "predictions.jsonl", records)
    summary = score_grounded_records(records)
    write_json(
        output / "metadata.json",
        {
            "summary": summary,
            "model_sha256": _digest(model / "model.json"),
            "pipeline": predictor.metadata(),
            "data_sha256": _digest(data / "metadata.json"),
            "meaning": "Generation uses cached development image features and fresh neural decoding. This is a factual target agreement experiment, not a runtime benchmark or independent human accuracy review. Signal misses are not removed from detection evaluation.",
        },
    )
    return summary


def score_grounded_records(records):
    counts = {
        key: [0, 0]
        for key in (
            "light_color",
            "position",
            "risk",
            "ahead",
            "vehicle_joint",
            "first_two_vehicle_joint",
        )
    }
    complete = exact = 0
    relation_expected = relation_reported = relation_correct = 0
    for record in records:
        target, generated = record["target_facts"], record["generated_facts"]
        complete += generated is not None
        exact += generated == target
        for key, fields in (
            ("lights", ("color",)),
            ("vehicles", ("position", "risk", "ahead_of")),
        ):
            by_id = {row["id"]: row for row in generated[key]} if generated else {}
            for row in target[key]:
                actual = by_id.get(row["id"], {})
                for field in fields:
                    name = {"color": "light_color", "ahead_of": "ahead"}.get(
                        field, field
                    )
                    counts[name][0] += actual.get(field) == row[field]
                    counts[name][1] += 1
                if key == "vehicles":
                    relation_expected += bool(row["ahead_of"])
                    relation_reported += bool(actual.get("ahead_of"))
                    relation_correct += (
                        bool(row["ahead_of"])
                        and actual.get("ahead_of") == row["ahead_of"]
                    )
                    correct = all(
                        actual.get(field) == row[field]
                        for field in ("position", "risk")
                    )
                    counts["vehicle_joint"][0] += correct
                    counts["vehicle_joint"][1] += 1
                    if row["id"] <= 2:
                        counts["first_two_vehicle_joint"][0] += correct
                        counts["first_two_vehicle_joint"][1] += 1
    return {
        "observations": len(records),
        "complete_journals": complete,
        "exact_fact_journals": exact,
        "relative_order": {
            "reference_relations": relation_expected,
            "reported_relations": relation_reported,
            "correct_relations": relation_correct,
            "precision": relation_correct / relation_reported
            if relation_reported
            else None,
            "recall": relation_correct / relation_expected
            if relation_expected
            else None,
        },
        "fields": {
            key: {
                "correct": correct,
                "total": total,
                "agreement": correct / total if total else None,
            }
            for key, (correct, total) in counts.items()
        },
    }


def _signal_evaluation(example, facts, *, use_input_colors=False):
    from src.traffic_evaluate import evaluate_lights

    objects = objects_from_observation(example["detector_input"])
    emitted = {row["id"]: row["color"] for row in facts["lights"]} if facts else {}
    by_box = {
        tuple(row["box"]): emitted.get(row["id"], "unknown")
        for row in objects
        if row["kind"] == "light"
    }
    predictions = [
        {**row, "color": by_box.get(tuple(row["box"]), "unknown")}
        for row in example["detector_input"]["traffic_lights"]
    ]
    if use_input_colors:
        predictions = example["detector_input"]["traffic_lights"]
    width, height = example["input_size"]
    references = []
    for row in example["traffic_light_annotations"]:
        left, top, right, bottom = row["normalized_box"]
        references.append(
            {
                "x": left * width,
                "y": top * height,
                "w": (right - left) * width,
                "h": (bottom - top) * height,
                "attributes": {**row["attributes"], "state": row["color"]},
            }
        )
    result = evaluate_lights(predictions, tuple(references))
    result["colored_predictions"] = sum(
        row["color"] != "unknown" for row in predictions
    )
    return result


def _light_totals(evaluations):
    totals = {
        "reference_lights": 0,
        "resolved_reference_lights": 0,
        "detected_lights": 0,
        "matched_lights": 0,
        "reported_colors": 0,
        "correct_colors": 0,
    }
    for value in evaluations:
        metrics = value["all"]
        totals["reference_lights"] += metrics["reference"]
        totals["resolved_reference_lights"] += metrics["resolved_reference"]
        totals["detected_lights"] += metrics["detected"]
        totals["matched_lights"] += metrics["matched"]
        totals["reported_colors"] += value["colored_predictions"]
        totals["correct_colors"] += metrics["matched_color_correct"]
    totals["reported_color_precision"] = (
        totals["correct_colors"] / totals["reported_colors"]
        if totals["reported_colors"]
        else None
    )
    totals["correct_color_recall"] = (
        totals["correct_colors"] / totals["resolved_reference_lights"]
        if totals["resolved_reference_lights"]
        else None
    )
    return totals


def report_grounded_accuracy(
    directory: Path, *, journal_path: Path, output_directory: Path
):
    """Compare complete generated facts and preserve full signal recall denominators."""
    if output_directory.exists():
        raise ValueError("Use a new accuracy report directory.")
    data = directory / "journal_grounded" / "data"
    metadata = read_json(data / "metadata.json")
    validation = data / "validation.jsonl"
    if _digest(validation) != metadata["datasets"]["validation"]:
        raise ValueError("The accuracy reference targets changed.")
    examples = {row["observation_id"]: row for row in read_jsonl(validation)}
    baseline_path = (
        directory / "journal_single" / "validation_decoder2_1200" / "journal.jsonl"
    )
    baseline = {row["observation_id"]: row for row in read_jsonl(baseline_path)}
    source = read_jsonl(journal_path)
    if len({row["observation_id"] for row in source}) != len(source) or any(
        row["observation_id"] not in examples for row in source
    ):
        raise ValueError(
            "Accuracy evaluation requires unique development observations."
        )
    pattern = re.compile(
        r"(?:car|bus|truck|motorbike|motorcycle|bicycle)\s+(left adjacent|right adjacent|in front|alignment unclear|centre, alignment unclear)(?:,\s*(merge|ram|proximity) risk)?",
        re.IGNORECASE,
    )
    records, emitted_lights, original_lights = [], [], []
    baseline_correct = baseline_total = baseline_exact = 0
    unsupported_before = unsupported_after = 0
    for row in source:
        identity = row["observation_id"]
        example = examples[identity]
        if row["input_pixel_hash"] != example["input_pixel_hash"]:
            raise ValueError(
                "Accuracy evaluation pixels differ from development inputs."
            )
        if "generated_facts" in row:
            facts = row["generated_facts"]
        else:
            small = row.get("small") or {}
            structured = small.get("structured_output") or {}
            facts = (
                structured.get("journal_facts") if row.get("final_caption") else None
            )
        records.append(
            {
                "observation_id": identity,
                "target_facts": example["target_facts"],
                "generated_facts": facts,
            }
        )
        emitted_lights.append(_signal_evaluation(example, facts))
        objects = objects_from_observation(example["detector_input"])
        original_lights.append(_signal_evaluation(example, None, use_input_colors=True))
        previous = baseline[identity].get("final_caption") or ""
        clauses = pattern.findall(previous)
        matched = 0
        for index, target in enumerate(example["target_facts"]["vehicles"][:2]):
            correct = False
            if index < len(clauses):
                position, risk = clauses[index]
                predicted = POSITION_LABELS[position.capitalize()]
                correct = (
                    predicted == target["position"]
                    and (risk.lower() or "none") == target["risk"]
                )
            matched += correct
            baseline_correct += correct
            baseline_total += 1
        baseline_exact += matched == len(example["target_facts"]["vehicles"][:2])
        supported = {
            obj["color"]
            for obj in objects
            if obj["kind"] == "light" and obj["color"] != "unknown"
        }
        previous_colors = {
            color.replace(" and ", "_")
            for color in re.findall(
                r"red and yellow|red|yellow|green|off", previous.lower()
            )
        }
        current_colors = (
            {light["color"] for light in facts["lights"] if light["color"] != "unknown"}
            if facts
            else set()
        )
        unsupported_before += bool(previous_colors - supported)
        unsupported_after += bool(current_colors - supported)
    summary = score_grounded_records(records)
    summary["baseline_first_two_vehicle_joint"] = {
        "correct": baseline_correct,
        "total": baseline_total,
        "agreement": baseline_correct / baseline_total if baseline_total else None,
        "exact_observations": baseline_exact,
        "association": "Legacy vehicle clauses are compared in emitted order to the first two object IDs. Legacy captions do not contain explicit object references.",
    }
    summary["frames_with_colors_absent_from_detector_evidence"] = {
        "baseline": unsupported_before,
        "grounded": unsupported_after,
    }
    summary["grounded_signal_colors"] = _light_totals(emitted_lights)
    summary["original_detector_signal_colors"] = _light_totals(original_lights)
    write_jsonl(output_directory / "observations.jsonl", records)
    write_json(
        output_directory / "report.json",
        {
            "summary": summary,
            "journal_sha256": _digest(journal_path),
            "baseline_journal_sha256": _digest(baseline_path),
            "dataset_metadata_sha256": _digest(data / "metadata.json"),
            "meaning": "The same development observations are used for comparison. Vehicle agreement is imitation of automatic annotations and does not verify traffic flow or collisions. Signal correctness uses one to one matching against DTLD references, retaining all missed reference lights in recall denominators. Unknown output colors do not count as correct resolved colors. This is development evaluation, not official test accuracy.",
        },
    )
    return summary
