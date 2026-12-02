"""Fit the expanded local study while reserving a small human review partition."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch

from src.dtld_adapter import decode_observation
from src.evaluate import read_jsonl
from src.experiment import read_json, write_json, write_jsonl
from src.journal_data import TASK_ID, annotation_example
from src.journal_export import selected_structure
from src.journal_fusion import FEATURE_VERSION as SCENE_VERSION
from src.journal_fusion import scene_features
from src.journal_grounded_training import (
    _load_data,
    aligned_targets,
    train_grounded_journal,
)
from src.journal_grounding import (
    SLOTS,
    VERSION,
    fact_segments,
    object_features,
    object_geometry,
    objects_from_observation,
)
from src.journal_single_training import _digest
from src.nearby_map import NearbySettings, build_nearby_map
from src.study_data import pixel_hash
from src.traffic import TrafficCaptioner, TrafficSettings
from src.vehicle_geometry import GeometryFilter

PROTOCOL = "local_training_and_fifty_manual_scenes_v1"
FIXED_EPOCHS = 4


def _signature(value) -> str:
    import json

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def partition_review_scenes(observations, original_rows, *, review_count=50, seed=5037):
    """Choose whole unseen sequences using counts and city identities only."""
    if type(review_count) is not int or review_count < 1:
        raise ValueError("The manual review count must be a positive integer.")
    roles = {}
    for row in original_rows:
        previous = roles.setdefault(row["sequence_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("The original sequence roles are inconsistent.")
    groups = defaultdict(list)
    seen = set()
    for observation in observations:
        if observation.observation_id in seen or observation.sequence_id not in roles:
            raise ValueError("The local inventory must have unique known observations.")
        seen.add(observation.observation_id)
        groups[observation.sequence_id].append(observation)
    eligible = sorted(sequence for sequence in groups if roles[sequence] == "test")
    if sum(len(groups[sequence]) for sequence in eligible) < review_count:
        raise ValueError("Too few previously unused observations remain for review.")
    cities = {groups[sequence][0].city for sequence in eligible}
    best = None
    for count in range(1, len(eligible) + 1):
        for selected in combinations(eligible, count):
            total = sum(len(groups[sequence]) for sequence in selected)
            city_counts = Counter()
            for sequence in selected:
                city_counts[groups[sequence][0].city] += len(groups[sequence])
            if total < review_count or len(city_counts) < min(2, len(cities)):
                continue
            imbalance = max(city_counts.values()) - min(city_counts.values())
            key = (
                total - review_count,
                -count,
                imbalance,
                _signature([seed, selected]),
            )
            if best is None or key < best[0]:
                best = (key, selected)
    if best is None:
        raise ValueError("Could not select the declared city and review coverage.")
    held_sequences = set(best[1])
    ordered_groups = sorted(
        held_sequences, key=lambda sequence: _signature([seed, sequence])
    )
    quotas = dict.fromkeys(ordered_groups, 0)
    remaining = review_count
    while remaining:
        for sequence in ordered_groups:
            if quotas[sequence] < len(groups[sequence]) and remaining:
                quotas[sequence] += 1
                remaining -= 1
    selected_ids = set()
    for sequence, quota in quotas.items():
        rows = sorted(groups[sequence], key=lambda row: row.relative_path)
        indexes = np.linspace(0, len(rows) - 1, quota).round().astype(int)
        selected_ids.update(rows[index].observation_id for index in indexes)
    result = []
    for observation in sorted(observations, key=lambda row: row.relative_path):
        split = (
            "review"
            if observation.observation_id in selected_ids
            else "review_buffer"
            if observation.sequence_id in held_sequences
            else "train"
        )
        result.append(
            {
                "observation_id": observation.observation_id,
                "sequence_id": observation.sequence_id,
                "city": observation.city,
                "relative_path": observation.relative_path,
                "timestamp_raw": observation.timestamp_raw,
                "split": split,
                "original_split": roles[observation.sequence_id],
            }
        )
    return result


def _prepared_study(directory: Path):
    metadata = read_json(directory / "partition.json")
    if (
        metadata.get("protocol") != PROTOCOL
        or _digest(directory / "partition.jsonl") != metadata["partition_sha256"]
    ):
        raise ValueError("The manual review partition changed.")
    rows = read_jsonl(directory / "partition.jsonl")
    training = {row["sequence_id"] for row in rows if row["split"] == "train"}
    review = {
        row["sequence_id"]
        for row in rows
        if row["split"] in {"review", "review_buffer"}
    }
    if training & review or any(
        row["original_split"] != "test" for row in rows if row["split"] == "review"
    ):
        raise ValueError("Human review scenes must remain unseen driving sequences.")
    return rows, metadata


def prepare_review_study(
    study, directory: Path, *, output_directory=None, review_count=50, seed=5037
):
    from src.focused_workflow import _prepared

    original_rows, _ = _prepared(study, directory)
    observations = study._inventory()
    target = output_directory or directory / "journal_review50"
    previous, _, tensors = _load_data(directory / "journal_grounded" / "data")
    previous_rows = previous["train"] + previous["validation"]
    previous_indexes = {
        row["observation_id"]: index for index, row in enumerate(previous_rows)
    }
    if not target.exists():
        partition = partition_review_scenes(
            list(observations.values()),
            original_rows,
            review_count=review_count,
            seed=seed,
        )
        review_hashes = {}
        previously_seen_hashes = {row["input_pixel_hash"] for row in previous_rows}
        for row in partition:
            if row["split"] != "review":
                continue
            rgb = cv2.cvtColor(
                decode_observation(observations[row["observation_id"]]),
                cv2.COLOR_BGR2RGB,
            )
            digest = pixel_hash(rgb)
            if digest in previously_seen_hashes or digest in review_hashes.values():
                raise ValueError(
                    "A review scene duplicates an earlier model input. Choose a different seed."
                )
            row["input_pixel_hash"] = digest
            review_hashes[row["observation_id"]] = digest
        source_profile = read_json(
            directory / "journal_single" / "runtime" / "profile.json"
        )
        warm_start = Path(source_profile["small"]["directory"])
        warm_profile = read_json(warm_start / "model.json")
        if warm_profile.get("feature_version") != VERSION or warm_profile.get(
            "configuration", {}
        ).get("data_metadata_sha256") != _digest(
            directory / "journal_grounded" / "data" / "metadata.json"
        ):
            raise ValueError(
                "Start the expanded study from the current grounded model."
            )
        target.mkdir(parents=True)
        write_json(target / "source_profile.json", source_profile)
        write_json(
            target / "annotation_settings.json",
            read_json(directory / "nearby_map.json")["settings"],
        )
        write_jsonl(target / "partition.jsonl", partition)
        write_json(
            target / "partition.json",
            {
                "schema": 1,
                "protocol": PROTOCOL,
                "seed": seed,
                "review_count": review_count,
                "partition_sha256": _digest(target / "partition.jsonl"),
                "original_manifest_sha256": _digest(directory / "manifest.jsonl"),
                "source_profile_sha256": _digest(target / "source_profile.json"),
                "annotation_settings_sha256": _digest(
                    target / "annotation_settings.json"
                ),
                "warm_start_directory": str(warm_start.resolve()),
                "warm_start_weights_sha256": _digest(warm_start / "network.pt"),
                "frame_counts": dict(Counter(row["split"] for row in partition)),
                "sequence_counts": {
                    split: len(
                        {
                            row["sequence_id"]
                            for row in partition
                            if row["split"] == split
                        }
                    )
                    for split in ("train", "review", "review_buffer")
                },
                "meaning": "The user authorized a new local study with fifty manual scenes and all other eligible frames for training. Original pilot, validation and test roles are retired for this new model. Earlier datasets and results are preserved. Review scenes are selected from previously unused sequences using counts and city identities without caption or label quality selection. Entire review sequences remain excluded from training. The review partition cannot select checkpoints or hyperparameters.",
            },
        )
    partition, protocol = _prepared_study(target)
    if protocol["review_count"] != review_count or protocol["seed"] != seed:
        raise ValueError("The existing review study uses different selection settings.")
    if (target / "data" / "metadata.json").is_file():
        return read_json(target / "data" / "metadata.json")
    source_profile = read_json(target / "source_profile.json")
    if (
        _digest(target / "source_profile.json") != protocol["source_profile_sha256"]
        or _digest(target / "annotation_settings.json")
        != protocol["annotation_settings_sha256"]
    ):
        raise ValueError("The expanded study input settings changed.")
    torch.set_num_threads(6)
    perception = TrafficCaptioner(
        detector_directory=Path(source_profile["detector_directory"]),
        color_directory=Path(source_profile["color_directory"]),
        memory_format="channels_last",
    )
    encoder = perception.color_classifier.extractor.model
    filtering = GeometryFilter(**source_profile["geometry_filter"])
    map_settings = NearbySettings(**read_json(target / "annotation_settings.json"))
    shards = target / "training_cache"
    shards.mkdir(exist_ok=True)
    holdout_hashes = {
        row["input_pixel_hash"] for row in partition if row["split"] == "review"
    }
    examples, values, duplicate_ids = [], defaultdict(list), []
    train_rows = [row for row in partition if row["split"] == "train"]
    for index, row in enumerate(train_rows):
        identity = row["observation_id"]
        observation = observations[identity]
        rgb = cv2.cvtColor(decode_observation(observation), cv2.COLOR_BGR2RGB)
        digest = pixel_hash(rgb)
        if digest in holdout_hashes:
            duplicate_ids.append(identity)
            continue
        info_path, array_path = shards / f"{identity}.json", shards / f"{identity}.npz"
        if info_path.is_file() and array_path.is_file():
            cached = read_json(info_path)
            if (
                cached["example"]["input_pixel_hash"] != digest
                or _digest(array_path) != cached["array_sha256"]
            ):
                raise ValueError("A resumable training scene changed.")
            example = cached["example"]
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
        else:
            height, width = rgb.shape[:2]
            previous_index = previous_indexes.get(identity)
            if previous_index is not None:
                old = previous_rows[previous_index]
                if old["input_pixel_hash"] != digest:
                    raise ValueError(
                        "An existing training image changed before expansion."
                    )
                example = {**old, **row, "input_pixel_hash": digest, "split": "train"}
                raw = example["detector_input"]
                objects = objects_from_observation(raw)
                arrays = {
                    key: tensors[key][previous_index].numpy().copy()
                    for key in ("features", "crops", "geometry", "object_mask")
                }
            else:
                detected = perception.observe(rgb)
                raw = {
                    "vehicles": filtering.apply(detected["vehicles"], (width, height)),
                    "traffic_lights": [
                        {
                            key: light[key]
                            for key in ("class_name", "score", "box", "color")
                        }
                        for light in detected["traffic_lights"]
                    ],
                }
                example = annotation_example(
                    {
                        **row,
                        "split": "train",
                        "input_size": [width, height],
                        "input_pixel_hash": digest,
                        "teacher_vehicles": raw["vehicles"],
                        "reference_signals": list(observation.labels),
                    },
                    map_settings,
                    TrafficSettings(),
                )
                example.update(
                    row, split="train", detector_input=raw, input_pixel_hash=digest
                )
                objects = objects_from_observation(raw)
                arrays = {
                    "features": scene_features(
                        encoder, [rgb], memory_format="channels_last"
                    )[0].numpy(),
                    "crops": object_features(
                        encoder, rgb, objects, memory_format="channels_last"
                    ).numpy(),
                    "geometry": object_geometry(objects, (width, height)),
                    "object_mask": np.asarray(
                        [1] * len(objects) + [0] * (SLOTS - len(objects)),
                        dtype=np.int64,
                    ),
                }
            example["vehicle_annotations"] = build_nearby_map(
                raw["vehicles"], (width, height), map_settings
            )
            facts, labels, _ = aligned_targets(example, objects)
            example.update(
                objects=objects,
                target_facts=facts,
                target_text=" ".join(fact_segments(facts)),
                human_reviewed=False,
            )
            arrays.update(labels)
            np.savez_compressed(array_path, **arrays)
            write_json(
                info_path, {"example": example, "array_sha256": _digest(array_path)}
            )
        examples.append(example)
        for key, value in arrays.items():
            values[key].append(value)
        if (index + 1) % 25 == 0:
            print(
                f"Expanded training features {index + 1}/{len(train_rows)}.", flush=True
            )
    training_sequences = {row["sequence_id"] for row in examples}
    held_sequences = {
        row["sequence_id"] for row in partition if row["split"] != "train"
    }
    if training_sequences & held_sequences:
        raise ValueError("A review sequence entered training.")
    data = target / "data"
    scene_cache = data / "scene_features"
    scene_cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        scene_cache / "features.npz", features=np.stack(values.pop("features"))
    )
    write_jsonl(
        scene_cache / "inputs.jsonl",
        [
            {
                key: row[key]
                for key in (
                    "observation_id",
                    "sequence_id",
                    "input_pixel_hash",
                    "split",
                )
            }
            for row in examples
        ],
    )
    write_json(
        scene_cache / "metadata.json",
        {
            "feature_version": SCENE_VERSION,
            "features_sha256": _digest(scene_cache / "features.npz"),
            "inputs_sha256": _digest(scene_cache / "inputs.jsonl"),
            "frame_counts": {"train": len(examples), "validation": 0},
        },
    )
    np.savez_compressed(
        data / "features.npz", **{key: np.stack(value) for key, value in values.items()}
    )
    write_jsonl(data / "train.jsonl", examples)
    write_jsonl(data / "validation.jsonl", [])
    metadata = {
        "task_id": TASK_ID,
        "protocol": PROTOCOL,
        "feature_version": VERSION,
        "selection_strategy": "fixed_epochs",
        "partition_sha256": protocol["partition_sha256"],
        "scene_features_directory": str(scene_cache.resolve()),
        "scene_features_metadata_sha256": _digest(scene_cache / "metadata.json"),
        "features_sha256": _digest(data / "features.npz"),
        "datasets": {
            split: _digest(data / f"{split}.jsonl") for split in ("train", "validation")
        },
        "frame_counts": {
            "train": len(examples),
            "validation": 0,
            "manual_review": review_count,
        },
        "training_sequences": sorted(training_sequences),
        "review_sequences": sorted(held_sequences),
        "duplicate_training_frames_excluded": duplicate_ids,
        "geometry_filter": source_profile["geometry_filter"],
        "supervision": "Training uses automatic vehicle geometry targets and DTLD reference signal states aligned to predicted objects. Human review observations and judgments are excluded. No new manual traffic flow labels are introduced.",
        "meaning": "The prior local partitions have been revised with explicit user authorization. The reserved manual scenes and every frame from their sequences remain excluded. Cached original image features are reused only after pixel hash verification. Fixed epoch fitting uses no validation observations. This run cannot report the earlier local validation or official test roles as independent results.",
    }
    write_json(data / "metadata.json", metadata)
    return metadata


def train_review_study(directory: Path, *, epochs=FIXED_EPOCHS, max_steps=None):
    target = directory / "journal_review50"
    partition, protocol = _prepared_study(target)
    data = target / "data"
    rows, metadata, _ = _load_data(data, allow_empty_validation=True)
    held = {row["observation_id"] for row in partition if row["split"] != "train"}
    held_sequences = {
        row["sequence_id"] for row in partition if row["split"] != "train"
    }
    if (
        rows["validation"]
        or any(
            row["observation_id"] in held or row["sequence_id"] in held_sequences
            for row in rows["train"]
        )
        or metadata["partition_sha256"] != protocol["partition_sha256"]
    ):
        raise ValueError("The reserved manual review partition entered fitting data.")
    warm_start = Path(protocol["warm_start_directory"])
    if _digest(warm_start / "network.pt") != protocol["warm_start_weights_sha256"]:
        raise ValueError("The expanded study warm start weights changed.")
    frozen_path = target / "frozen.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path)
        if frozen["epochs"] != epochs or frozen["weights_sha256"] != _digest(
            target / "model" / "network.pt"
        ):
            raise ValueError(
                "The review model is frozen. Use a new study for further training."
            )
        return read_json(target / "model" / "model.json")
    result = train_grounded_journal(
        directory,
        epochs=epochs,
        max_steps=max_steps,
        output_directory=target / "model",
        data_directory=data,
        warm_start_directory=warm_start,
        fixed_epochs=True,
    )
    if result["complete"]:
        profile = read_json(target / "source_profile.json")
        profile["small"] = {
            "directory": str((target / "model").resolve()),
            "fact_guidance": True,
            "relative_order": False,
        }
        write_json(target / "runtime" / "profile.json", profile)
        write_json(
            frozen_path,
            {
                "protocol": PROTOCOL,
                "epochs": epochs,
                "weights_sha256": result["weights_sha256"],
                "model_metadata_sha256": _digest(target / "model" / "model.json"),
                "training_metadata_sha256": _digest(data / "metadata.json"),
                "partition_sha256": protocol["partition_sha256"],
                "profile_sha256": _digest(target / "runtime" / "profile.json"),
                "meaning": "Weights, epoch count and runtime settings were fixed before generation or manual judgments on the fifty reserved scenes.",
            },
        )
    return result


def benchmark_review_study(
    study, directory: Path, *, review_directory: Path | None = None
):
    from src.journal_scene_review import _check_frozen, prepare_scene_reviews
    from src.journal_workflow import benchmark_observations

    target = review_directory or directory / "journal_review50"
    rows, protocol = _prepared_study(target)
    frozen = _check_frozen(target)
    profile = target / "runtime" / "profile.json"
    if frozen["partition_sha256"] != protocol["partition_sha256"]:
        raise ValueError("The frozen manual review model or partition changed.")
    output = target / "inference"
    if not output.exists():
        summary = benchmark_observations(
            study._inventory(),
            [row for row in rows if row["split"] == "review"],
            profile_path=profile,
            output_directory=output,
        )
    else:
        summary = read_json(output / "metadata.json")["summary"]
    prepare_scene_reviews(target)
    from src.journal_grounded_training import _light_totals, _signal_evaluation

    observations = study._inventory()
    light_evaluations = []
    for record in read_jsonl(output / "journal.jsonl"):
        if "input_size" not in record:
            frame = cv2.imdecode(
                np.frombuffer((output / record["frame_path"]).read_bytes(), np.uint8), 1
            )
            size = [frame.shape[1], frame.shape[0]]
        else:
            size = record["input_size"]
        observation = observations[record["observation_id"]]
        example = annotation_example(
            {
                "observation_id": observation.observation_id,
                "sequence_id": observation.sequence_id,
                "split": "review",
                "input_pixel_hash": next(
                    row["input_pixel_hash"]
                    for row in rows
                    if row["observation_id"] == observation.observation_id
                ),
                "input_size": size,
                "teacher_vehicles": [],
                "reference_signals": list(observation.labels),
            },
            NearbySettings(**read_json(target / "annotation_settings.json")),
            TrafficSettings(),
        )
        example["detector_input"] = record.get("perception") or {
            "vehicles": [],
            "traffic_lights": [],
        }
        structured = selected_structure(record)
        facts = structured.get("journal_facts") if record.get("final_caption") else None
        light_evaluations.append(_signal_evaluation(example, facts))
    write_json(
        target / "automatic_signal_report.json",
        {
            "summary": _light_totals(light_evaluations),
            "journal_sha256": _digest(output / "journal.jsonl"),
            "frozen_sha256": _digest(target / "frozen.json"),
            "review_role": frozen.get("review_role", "reserved_manual_review"),
            "meaning": "DTLD signal references are evaluated only after the model was frozen and inference completed. Unknown or missed signals do not count as correct colors. This report is separate from human scene verdicts and is not shown during manual review.",
        },
    )
    return summary
