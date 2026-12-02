"""Adapt signal detection with explicitly recorded vehicle teacher targets."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from src.dtld_adapter import decode_observation
from src.evaluate import read_jsonl
from src.experiment import read_json, write_json, write_jsonl
from src.study_data import pixel_hash, preprocess_frame
from src.traffic import MODEL_ID, REVISION, VEHICLES, TrafficCaptioner
from src.traffic_evaluate import evaluate_lights


@dataclass(frozen=True)
class SignalTrainingSettings:
    learning_rate: float = 0.00001
    weight_decay: float = 0.0001
    batch_size: int = 1
    decoder_layers: int = 1
    seed: int = 5037
    checkpoint_steps: int = 10
    gradient_clip: float = 1.0

    def __post_init__(self):
        for value in (self.learning_rate, self.gradient_clip):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    "Learning rate and gradient clip must be finite and positive."
                )
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative.")
        if any(
            type(value) is not int or value < 1
            for value in (self.batch_size, self.checkpoint_steps)
        ):
            raise ValueError(
                "Batch size and checkpoint interval must be positive integers."
            )
        if type(self.decoder_layers) is not int or self.decoder_layers < 0:
            raise ValueError("The trained decoder layer count must be nonnegative.")
        if type(self.seed) is not int:
            raise TypeError("The training seed must be an integer.")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signature(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _focused_rows(directory: Path) -> tuple[list[dict], str]:
    path = directory / "manifest.jsonl"
    rows = read_jsonl(path)
    sequences = {}
    identifiers = set()
    for row in rows:
        key, sequence, split = row["observation_id"], row["sequence_id"], row["split"]
        if key in identifiers or split not in {"train", "validation", "pilot", "test"}:
            raise ValueError(
                "Focused observations require distinct identifiers and known partitions."
            )
        identifiers.add(key)
        if sequence in sequences and sequences[sequence] != split:
            raise ValueError(
                "Focused training and evaluation sequences must be disjoint."
            )
        sequences[sequence] = split
    if not all(
        any(row["split"] == split for row in rows) for split in ("train", "validation")
    ):
        raise ValueError(
            "Signal adaptation requires training and validation observations."
        )
    return rows, _digest(path)


def _rgb(observation, expected_hash: str) -> np.ndarray:
    bgr = decode_observation(observation)
    rgb = preprocess_frame(bgr, (bgr.shape[1], bgr.shape[0]))
    if pixel_hash(rgb) != expected_hash:
        raise ValueError(
            f"Focused source pixels changed for {observation.observation_id}."
        )
    return np.array(rgb, copy=True)


def _box(box, width: int, height: int) -> list[float] | None:
    if len(box) != 4 or any(not math.isfinite(value) for value in box):
        raise ValueError("Detection boxes require four finite coordinates.")
    clipped = [
        min(max(float(value), 0.0), bound)
        for value, bound in zip(box, (width, height, width, height), strict=True)
    ]
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def _overlap(first, second) -> float:
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def teacher_vehicle_targets(
    predictions: list[dict], size: tuple[int, int], *, threshold: float = 0.7
) -> list[dict]:
    """Retain high score teacher vehicles as unverified training targets."""
    if not 0 < threshold <= 1:
        raise ValueError("The teacher threshold must be a positive probability.")
    retained = []
    for prediction in sorted(predictions, key=lambda row: row["score"], reverse=True):
        score = prediction["score"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Teacher scores must be finite probabilities.")
        if prediction["class_name"] not in VEHICLES or score < threshold:
            continue
        box = _box(prediction["box"], *size)
        if box is None or any(
            _overlap(box, previous["box"]) >= 0.7 for previous in retained
        ):
            continue
        retained.append(
            {
                "box": box,
                "class_name": prediction["class_name"],
                "category_id": prediction["category_id"],
                "score": float(score),
                "source": "frozen_teacher_pseudo_label",
                "verified": False,
            }
        )
    return retained


def _predictions(model, processor, rgb, torch, *, threshold: float) -> list[dict]:
    with torch.inference_mode():
        inputs = processor(images=rgb, return_tensors="pt")
        outputs = model(**inputs)
        detections = processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=[rgb.shape[:2]]
        )[0]
    return [
        {
            "class_name": model.config.id2label[label],
            "category_id": label,
            "box": box,
            "score": score,
        }
        for label, box, score in zip(
            detections["labels"].tolist(),
            detections["boxes"].tolist(),
            detections["scores"].tolist(),
            strict=True,
        )
    ]


def prepare_signal_targets(
    study,
    focused_directory: Path,
    output_directory: Path,
    *,
    teacher_threshold: float = 0.7,
    max_train_frames: int | None = None,
    max_validation_frames: int | None = None,
) -> dict:
    """Cache teacher vehicles and native signal references without reading test images."""
    rows, manifest_digest = _focused_rows(focused_directory)
    if not 0 < teacher_threshold <= 1:
        raise ValueError("The teacher threshold must be a positive probability.")
    limits = {"train": max_train_frames, "validation": max_validation_frames}
    if any(
        value is not None and (type(value) is not int or value < 1)
        for value in limits.values()
    ):
        raise ValueError("Teacher frame limits must be positive integers.")
    chosen = []
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        chosen.extend(selected[: limits[split]])
    inputs = {
        "manifest": manifest_digest,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "teacher_threshold": teacher_threshold,
        "cache_threshold": min(0.25, teacher_threshold),
        "frame_limits": limits,
        "observation_ids": [row["observation_id"] for row in chosen],
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    input_path = output_directory / "teacher_inputs.json"
    target_path = output_directory / "teacher_targets.jsonl"
    metadata_path = output_directory / "teacher_metadata.json"
    if input_path.exists() and read_json(input_path) != inputs:
        raise ValueError("Teacher inputs changed. Use a separate adaptation directory.")
    write_json(input_path, inputs)
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        if metadata["targets"] != _digest(target_path) or metadata[
            "inputs"
        ] != _signature(inputs):
            raise ValueError("The cached teacher targets changed.")
        return metadata
    pending = output_directory / "teacher_targets.partial.jsonl"
    previous = read_jsonl(pending) if pending.exists() else []
    cached = {row["observation_id"]: row for row in previous}
    if len(cached) != len(previous) or not cached.keys() <= set(
        inputs["observation_ids"]
    ):
        raise ValueError(
            "Partial teacher targets do not match the focused observations."
        )
    observations = study._inventory()
    source_digests = {}
    for row in chosen:
        source = Path(row["source_label_file"])
        if source not in source_digests:
            source_digests[source] = _digest(source)
        if source_digests[source] != row["source_label_sha256"]:
            raise ValueError(
                "Focused source annotations changed before teacher preparation."
            )
    teacher = TrafficCaptioner()
    model, processor, torch = teacher.model, teacher.processor, teacher._torch
    label_names = {name: index for index, name in model.config.id2label.items()}
    signal_id = label_names["traffic light"]
    with pending.open("a", encoding="utf-8", newline="\n") as stream:
        for row in chosen:
            if row["observation_id"] in cached:
                if (
                    cached[row["observation_id"]]["input_pixel_hash"]
                    != row["input_pixel_hash"]
                ):
                    raise ValueError(
                        "Cached teacher pixels differ from focused preparation."
                    )
                continue
            observation = observations[row["observation_id"]]
            if observation.sequence_id != row["sequence_id"]:
                raise ValueError("The focused observation sequence changed.")
            rgb = _rgb(observation, row["input_pixel_hash"])
            height, width = rgb.shape[:2]
            predictions = _predictions(
                model, processor, rgb, torch, threshold=inputs["cache_threshold"]
            )
            vehicles = teacher_vehicle_targets(
                predictions, (width, height), threshold=teacher_threshold
            )
            signals, references = [], []
            for label in observation.labels:
                box = _box(
                    [
                        label["x"],
                        label["y"],
                        label["x"] + label["w"],
                        label["y"] + label["h"],
                    ],
                    width,
                    height,
                )
                if box is None:
                    continue
                signals.append(
                    {
                        "box": box,
                        "class_name": "traffic light",
                        "category_id": signal_id,
                        "source": "dtld_ground_truth",
                    }
                )
                references.append(
                    {
                        "x": box[0],
                        "y": box[1],
                        "w": box[2] - box[0],
                        "h": box[3] - box[1],
                        "attributes": label["attributes"],
                    }
                )
            record = {
                "observation_id": row["observation_id"],
                "sequence_id": row["sequence_id"],
                "split": row["split"],
                "input_pixel_hash": row["input_pixel_hash"],
                "input_size": [width, height],
                "teacher_vehicles": vehicles,
                "teacher_predictions": predictions,
                "source_label_sha256": row["source_label_sha256"],
                "reference_signals": references,
            }
            if row["split"] == "train":
                record["training_targets"] = signals + vehicles
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            cached[row["observation_id"]] = record
            print(
                f"Teacher {row['split']} {row['observation_id'][:12]} signals {len(signals)} vehicle pseudo labels {len(vehicles)}",
                flush=True,
            )
    ordered = [cached[row["observation_id"]] for row in chosen]
    write_jsonl(target_path, ordered)
    metadata = {
        "inputs": _signature(inputs),
        "manifest": manifest_digest,
        "targets": _digest(target_path),
        "teacher": teacher.metadata(),
        "teacher_threshold": teacher_threshold,
        "frame_counts": {
            split: sum(row["split"] == split for row in ordered) for split in limits
        },
        "limited_subset": any(value is not None for value in limits.values()),
        "meaning": "Signal boxes come from DTLD annotations. Vehicle targets are unverified frozen teacher predictions, not factual vehicle labels. Validation references and teacher agreement are excluded from training. Pilot and test images are not decoded.",
    }
    write_json(metadata_path, metadata)
    return metadata


def configure_trainable_parameters(model, decoder_layers: int) -> dict:
    """Freeze visual feature extraction and adapt decoder heads with vehicle replay."""
    layers = model.model.decoder.layers
    if type(decoder_layers) is not int or not 0 <= decoder_layers <= len(layers):
        raise ValueError(
            "The trained decoder layer count exceeds the available layers."
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = [
        model.class_embed,
        model.bbox_embed,
        model.model.enc_score_head,
        model.model.enc_bbox_head,
    ]
    if decoder_layers:
        modules.extend(layers[-decoder_layers:])
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return {
        "trained_decoder_layers": decoder_layers,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "frozen_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if not parameter.requires_grad
        ),
    }


def _training_mode(model, decoder_layers: int):
    model.train()
    model.model.backbone.eval()
    model.model.encoder.eval()
    for module in model.modules():
        parameters = list(module.parameters())
        if parameters and not any(parameter.requires_grad for parameter in parameters):
            module.eval()
    frozen_count = len(model.model.decoder.layers) - decoder_layers
    for layer in model.model.decoder.layers[:frozen_count]:
        layer.eval()


def coco_annotations(targets: list[dict], image_id: int) -> dict:
    annotations = []
    for target in targets:
        x1, y1, x2, y2 = target["box"]
        if (
            not all(math.isfinite(value) for value in (x1, y1, x2, y2))
            or x2 <= x1
            or y2 <= y1
        ):
            raise ValueError("Training boxes must have finite positive dimensions.")
        annotations.append(
            {
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "category_id": target["category_id"],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            }
        )
    return {"image_id": image_id, "annotations": annotations}


def _rng_state(torch) -> dict:
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [algorithm, keys.tolist(), position, has_gauss, cached_gaussian],
        "torch": torch.get_rng_state(),
    }


def _restore_rng(state: dict, torch):
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state(
        (
            algorithm,
            np.asarray(keys, dtype=np.uint32),
            position,
            has_gauss,
            cached_gaussian,
        )
    )
    torch.set_rng_state(state["torch"])


def _checkpoint(path: Path, model, optimizer, state: dict, signature: str, torch):
    pending = path.with_suffix(".pt.pending")
    torch.save(
        {
            "signature": signature,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "progress": state,
            "rng": _rng_state(torch),
        },
        pending,
    )
    pending.replace(path)


def _teacher_agreement(
    predictions: list[dict], teacher: list[dict], *, threshold: float
) -> tuple[int, int, int]:
    vehicles = [
        row
        for row in predictions
        if row["class_name"] in VEHICLES and row["score"] >= threshold
    ]
    candidates = sorted(
        (
            (_overlap(actual["box"], predicted["box"]), i, j)
            for i, actual in enumerate(teacher)
            for j, predicted in enumerate(vehicles)
            if actual["class_name"] == predicted["class_name"]
        ),
        reverse=True,
    )
    used_teacher, used_student = set(), set()
    for overlap, i, j in candidates:
        if overlap >= 0.5 and i not in used_teacher and j not in used_student:
            used_teacher.add(i)
            used_student.add(j)
    return len(teacher), len(vehicles), len(used_teacher)


def _validation_report(
    model, processor, torch, rows, observations, teacher_threshold: float
) -> dict:
    model.eval()
    totals = {
        "reference": 0,
        "detected": 0,
        "matched": 0,
        "false_positives": 0,
        "misses": 0,
    }
    vehicle_teacher, vehicle_student, vehicle_matches = 0, 0, 0
    for row in rows:
        rgb = _rgb(observations[row["observation_id"]], row["input_pixel_hash"])
        predictions = _predictions(
            model, processor, rgb, torch, threshold=min(0.5, teacher_threshold)
        )
        lights = [
            {"box": prediction["box"], "score": prediction["score"], "color": "unknown"}
            for prediction in predictions
            if prediction["class_name"] == "traffic light"
            and prediction["score"] >= 0.5
        ]
        report = evaluate_lights(lights, tuple(row["reference_signals"]))["all"]
        for key in totals:
            totals[key] += report[key]
        student_vehicles = teacher_vehicle_targets(
            predictions, (rgb.shape[1], rgb.shape[0]), threshold=teacher_threshold
        )
        actual, emitted, matched = _teacher_agreement(
            student_vehicles, row["teacher_vehicles"], threshold=teacher_threshold
        )
        vehicle_teacher += actual
        vehicle_student += emitted
        vehicle_matches += matched
    totals["precision"] = (
        totals["matched"] / totals["detected"] if totals["detected"] else None
    )
    totals["recall"] = (
        totals["matched"] / totals["reference"] if totals["reference"] else None
    )
    return {
        "observations": len(rows),
        "signal_detection": totals,
        "vehicle_teacher_agreement": {
            "teacher_boxes": vehicle_teacher,
            "student_boxes": vehicle_student,
            "matched": vehicle_matches,
            "recall": vehicle_matches / vehicle_teacher if vehicle_teacher else None,
            "precision": vehicle_matches / vehicle_student if vehicle_student else None,
            "meaning": "Agreement with unverified teacher detections. This is not factual vehicle accuracy.",
        },
    }


def train_signal_detector(
    study,
    focused_directory: Path,
    output_directory: Path,
    *,
    epochs: int = 3,
    max_steps: int | None = None,
    settings: SignalTrainingSettings | None = None,
    resume: bool = True,
) -> dict:
    """Adapt a single native detector and save resumable completed optimizer steps."""
    if (
        type(epochs) is not int
        or epochs < 1
        or max_steps is not None
        and (type(max_steps) is not int or max_steps < 1)
    ):
        raise ValueError(
            "Epochs and optional total optimizer step limit must be positive integers."
        )
    settings = settings or SignalTrainingSettings()
    _, manifest_digest = _focused_rows(focused_directory)
    metadata = read_json(output_directory / "teacher_metadata.json")
    targets_path = output_directory / "teacher_targets.jsonl"
    if metadata["manifest"] != manifest_digest or metadata["targets"] != _digest(
        targets_path
    ):
        raise ValueError("Teacher targets or focused partitions changed.")
    rows = read_jsonl(targets_path)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if (
        not training
        or not validation
        or {row["sequence_id"] for row in training}
        & {row["sequence_id"] for row in validation}
    ):
        raise ValueError(
            "Signal training and validation require disjoint nonempty sequences."
        )
    if any("training_targets" in row for row in validation):
        raise ValueError("Validation observations must not contain training targets.")
    run_inputs = {
        "manifest": manifest_digest,
        "teacher_targets": metadata["targets"],
        "model_id": MODEL_ID,
        "revision": REVISION,
        "settings": asdict(settings),
        "num_denoising": 0,
    }
    signature = _signature(run_inputs)
    inputs_path = output_directory / "training_inputs.json"
    if inputs_path.exists() and read_json(inputs_path) != run_inputs:
        raise ValueError(
            "Signal training inputs changed. Use another adaptation directory."
        )
    write_json(inputs_path, run_inputs)
    student = TrafficCaptioner()
    model, processor, torch = student.model, student.processor, student._torch
    trainable = configure_trainable_parameters(model, settings.decoder_layers)
    model.config.num_denoising = 0
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    checkpoint_path = output_directory / "checkpoint.pt"
    state = {"epoch": 0, "batch_offset": 0, "steps": 0}
    if checkpoint_path.exists():
        if not resume:
            raise ValueError(
                "A signal training checkpoint exists. Enable resume or use another directory."
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != signature:
            raise ValueError(
                "The signal checkpoint identifies different training inputs."
            )
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        state = checkpoint["progress"]
        _restore_rng(checkpoint["rng"], torch)
    observations = study._inventory()
    baseline_path = output_directory / "validation_baseline.json"
    if baseline_path.exists():
        baseline = read_json(baseline_path)
        if baseline["signature"] != signature:
            raise ValueError(
                "The signal baseline identifies different training inputs."
            )
    else:
        if state["steps"]:
            raise ValueError("The resumed signal run has no frozen baseline report.")
        baseline = {
            "signature": signature,
            "report": _validation_report(
                model,
                processor,
                torch,
                validation,
                observations,
                metadata["teacher_threshold"],
            ),
        }
        write_json(baseline_path, baseline)
        _checkpoint(checkpoint_path, model, optimizer, state, signature, torch)
    started = perf_counter_ns()
    history_path = output_directory / "training_history.jsonl"
    if history_path.exists():
        previous = read_jsonl(history_path)
        uncommitted = [row for row in previous if row["step"] > state["steps"]]
        if uncommitted:
            write_jsonl(
                output_directory / "training_history.uncommitted.jsonl", uncommitted
            )
            write_jsonl(
                history_path, [row for row in previous if row["step"] <= state["steps"]]
            )
    with history_path.open("a", encoding="utf-8", newline="\n") as history:
        while state["epoch"] < epochs and (
            max_steps is None or state["steps"] < max_steps
        ):
            order = list(range(len(training)))
            random.Random(settings.seed + state["epoch"]).shuffle(order)
            batches = [
                order[index : index + settings.batch_size]
                for index in range(0, len(order), settings.batch_size)
            ]
            for offset in range(state["batch_offset"], len(batches)):
                step_started = perf_counter_ns()
                selected = [training[index] for index in batches[offset]]
                images = [
                    _rgb(observations[row["observation_id"]], row["input_pixel_hash"])
                    for row in selected
                ]
                annotations = [
                    coco_annotations(row["training_targets"], index)
                    for index, row in enumerate(selected)
                ]
                inputs = processor(
                    images=images, annotations=annotations, return_tensors="pt"
                )
                _training_mode(model, settings.decoder_layers)
                optimizer.zero_grad(set_to_none=True)
                output = model(**inputs)
                loss = output.loss
                if not bool(torch.isfinite(loss)):
                    raise ValueError(
                        "Signal training produced a nonfinite loss. The last completed checkpoint is retained."
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ),
                    settings.gradient_clip,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                state = {
                    "epoch": state["epoch"],
                    "batch_offset": offset + 1,
                    "steps": state["steps"] + 1,
                }
                if state["batch_offset"] == len(batches):
                    state = {
                        "epoch": state["epoch"] + 1,
                        "batch_offset": 0,
                        "steps": state["steps"],
                    }
                record = {
                    "step": state["steps"],
                    "epoch": state["epoch"],
                    "batch_offset": state["batch_offset"],
                    "loss": float(loss.detach()),
                    "elapsed_ns": perf_counter_ns() - step_started,
                    "observation_ids": [row["observation_id"] for row in selected],
                }
                history.write(json.dumps(record, allow_nan=False) + "\n")
                history.flush()
                print(
                    f"Signal step {state['steps']} loss {record['loss']:.5f}",
                    flush=True,
                )
                if (
                    state["steps"] % settings.checkpoint_steps == 0
                    or max_steps is not None
                    and state["steps"] >= max_steps
                    or state["batch_offset"] == 0
                ):
                    _checkpoint(
                        checkpoint_path, model, optimizer, state, signature, torch
                    )
                if max_steps is not None and state["steps"] >= max_steps:
                    break
    _checkpoint(checkpoint_path, model, optimizer, state, signature, torch)
    training_elapsed_ns = perf_counter_ns() - started
    candidate = _validation_report(
        model, processor, torch, validation, observations, metadata["teacher_threshold"]
    )
    model_directory = output_directory / "model"
    model.save_pretrained(model_directory)
    processor.save_pretrained(model_directory)
    report = {
        "signature": signature,
        "settings": asdict(settings),
        "progress": state,
        "requested_epochs": epochs,
        "total_step_limit": max_steps,
        "trainable": trainable,
        "training_elapsed_ns": training_elapsed_ns,
        "baseline": baseline["report"],
        "candidate": candidate,
        "teacher_limited_subset": metadata["limited_subset"],
        "qualified_for_deployment": False,
        "meaning": "One adapted native detector handles signals and vehicles in one runtime pass. Training signal boxes are DTLD references. Vehicle preservation uses unverified frozen teacher pseudo labels and agreement, which cannot establish factual vehicle accuracy. Test and pilot images are excluded. Only completed optimizer steps are resumable. Deployment requires fresh task calibration, held out factual evaluation and CPU deadline measurements.",
    }
    write_json(output_directory / "training_report.json", report)
    write_json(
        model_directory / "adaptation.json",
        {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "training_signature": signature,
            "checkpoint_steps": state["steps"],
            "qualified_for_deployment": False,
        },
    )
    return report


def _selection_score(report: dict) -> float | None:
    signal = report["signal_detection"]
    preservation = report["vehicle_teacher_agreement"]
    if preservation["teacher_boxes"] and any(
        preservation.get(key) is None or preservation[key] < 0.9
        for key in ("precision", "recall")
    ):
        return None
    precision, recall = signal["precision"], signal["recall"]
    if precision is None or recall is None or precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def select_signal_detector(
    study, focused_directory: Path, output_directory: Path
) -> dict:
    """Select a completed checkpoint by validation detection and vehicle preservation."""
    _, manifest_digest = _focused_rows(focused_directory)
    teacher = read_json(output_directory / "teacher_metadata.json")
    if teacher["manifest"] != manifest_digest or teacher["targets"] != _digest(
        output_directory / "teacher_targets.jsonl"
    ):
        raise ValueError("Signal selection inputs changed after target preparation.")
    if teacher["limited_subset"]:
        raise ValueError(
            "Final detector selection requires the complete prepared validation set."
        )
    training_report = read_json(output_directory / "training_report.json")
    if training_report["progress"]["epoch"] < training_report["requested_epochs"]:
        raise ValueError(
            "Complete the declared detector training before final selection."
        )
    target = output_directory / "selected_model"
    if target.exists():
        raise ValueError(
            "A detector has already been selected. Preserve this selection or use a separate output directory."
        )
    baseline = training_report["baseline"]
    best_score = _selection_score(baseline)
    best = None
    comparisons = [
        {
            "checkpoint": "original",
            "optimizer_steps": 0,
            "validation": baseline,
            "selection_score": best_score,
        }
    ]
    observations = study._inventory()
    validation = [
        row
        for row in read_jsonl(output_directory / "teacher_targets.jsonl")
        if row["split"] == "validation"
    ]
    loaded = TrafficCaptioner()
    model, processor, torch = loaded.model, loaded.processor, loaded._torch
    initial_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    paths = [
        *sorted(output_directory.glob("snapshot_boundary_*.pt")),
        output_directory / "checkpoint.pt",
    ]
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != training_report["signature"]:
            raise ValueError(
                "A detector candidate belongs to different training inputs."
            )
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        steps = checkpoint["progress"]["steps"]
        report = (
            training_report["candidate"]
            if steps == training_report["progress"]["steps"]
            else _validation_report(
                model,
                processor,
                torch,
                validation,
                observations,
                teacher["teacher_threshold"],
            )
        )
        score = _selection_score(report)
        comparisons.append(
            {
                "checkpoint": str(path.resolve()),
                "optimizer_steps": steps,
                "sha256": _digest(path),
                "validation": report,
                "selection_score": score,
            }
        )
        print(f"Detector selection step {steps} qualifying F1 {score}", flush=True)
        if score is not None and (best_score is None or score > best_score):
            best_score, best = score, path
    if best is None:
        model.load_state_dict(initial_state, strict=True)
    else:
        model.load_state_dict(
            torch.load(best, map_location="cpu", weights_only=True)["model"],
            strict=True,
        )
    model.save_pretrained(target)
    processor.save_pretrained(target)
    payload = {
        "manifest": manifest_digest,
        "training_signature": training_report["signature"],
        "selected_checkpoint": str(best.resolve()) if best else "original",
        "selected_model": str(target.resolve()),
        "comparisons": comparisons,
        "qualified_for_deployment": False,
        "criterion": "Maximize validation signal detection F1 subject to at least 90 percent precision and recall agreement with the unverified vehicle teacher. Keep the original detector when no candidate improves that score. This does not establish factual vehicle accuracy, color accuracy or CPU deadline compliance.",
    }
    write_json(output_directory / "selection.json", payload)
    return payload
