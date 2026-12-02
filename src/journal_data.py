"""Export automatic vehicle supervision and reference signal labels for journal training."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path

from src.evaluate import read_jsonl
from src.experiment import read_json, write_json, write_jsonl
from src.nearby_map import (
    GEOMETRY_VERSION,
    SOURCE,
    build_nearby_map,
    load_nearby_profile,
)
from src.traffic import VEHICLES, TrafficSettings, _iou
from src.traffic_evaluate import COLORS, sanitize_reference_signals

TASK_ID = "learned_traffic_journaling_v1"


def annotation_example(
    source: dict, settings, detection_settings: TrafficSettings
) -> dict:
    width, height = source["input_size"]
    vehicles = []
    for row in sorted(source["teacher_vehicles"], key=lambda item: -item["score"]):
        if (
            row["score"] < detection_settings.detection_threshold
            or row["class_name"] not in VEHICLES
        ):
            continue
        box = [
            max(0.0, min(value, bound))
            for value, bound in zip(
                row["box"], (width, height, width, height), strict=True
            )
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(
            _iou(box, other["box"]) >= detection_settings.duplicate_iou
            for other in vehicles
        ):
            continue
        vehicles.append({**row, "box": box})
    nearby = build_nearby_map(vehicles, (width, height), settings)
    references, invalid = sanitize_reference_signals(
        source["reference_signals"], (width, height)
    )
    lights = []
    for row in references:
        state = row.get("attributes", {}).get("state", "unknown")
        lights.append(
            {
                "normalized_box": [
                    row["x"] / width,
                    row["y"] / height,
                    (row["x"] + row["w"]) / width,
                    (row["y"] + row["h"]) / height,
                ],
                "color": state if state in COLORS else "unknown",
                "attributes": row.get("attributes", {}),
                "annotation_source": "dtld_reference",
            }
        )
    return {
        "observation_id": source["observation_id"],
        "sequence_id": source["sequence_id"],
        "split": source["split"],
        "input_pixel_hash": source["input_pixel_hash"],
        "input_size": source["input_size"],
        "vehicle_annotations": nearby,
        "traffic_light_annotations": lights,
        "invalid_signal_boxes_excluded": invalid,
        "human_reviewed": False,
        "supervision": {
            "vehicles": SOURCE,
            "traffic_lights": "dtld_reference",
            "meaning": "Vehicle positions and risk flags are automatic training targets. Reference signal colors are annotations. Neither source may be supplied as runtime model input.",
        },
    }


def prepare_journal_annotations(
    study, directory: Path, *, output_directory: Path | None = None
) -> dict:
    from src.focused_workflow import _digest, _prepared

    manifest, _ = _prepared(study, directory)
    target = output_directory or directory / "journal_annotations"
    if target.exists():
        raise ValueError("Use a new directory for revised journal annotations.")
    settings, profile = load_nearby_profile(directory / "nearby_map.json")
    teacher_directory = directory / "detector"
    metadata = read_json(teacher_directory / "teacher_metadata.json")
    teacher_path = teacher_directory / "teacher_targets.jsonl"
    if metadata["targets"] != _digest(teacher_path) or metadata["manifest"] != _digest(
        directory / "manifest.jsonl"
    ):
        raise ValueError("The cached detector annotations or source manifest changed.")
    rows = read_jsonl(teacher_path)
    sources = {
        row["observation_id"]: row
        for row in manifest
        if row["split"] in {"train", "validation"}
    }
    if (
        len(rows) != len(sources)
        or {row["observation_id"] for row in rows} != sources.keys()
    ):
        raise ValueError(
            "Journal annotations require exactly the prepared development observations."
        )
    observations = study._inventory()
    exported = {"train": [], "validation": []}
    detection_settings = TrafficSettings()
    for row in rows:
        source = sources[row["observation_id"]]
        if any(
            row[key] != source[key]
            for key in (
                "sequence_id",
                "split",
                "input_pixel_hash",
                "input_size",
                "source_label_sha256",
            )
        ):
            raise ValueError(
                "A cached annotation no longer matches its prepared observation."
            )
        example = annotation_example(row, settings, detection_settings)
        example.update(
            image=str(observations[row["observation_id"]].file_path.resolve()),
            relative_path=source["relative_path"],
            timestamp_raw=source["timestamp_raw"],
        )
        exported[row["split"]].append(example)
    for split, examples in exported.items():
        write_jsonl(target / f"{split}.jsonl", examples)
    result = {
        "task_id": TASK_ID,
        "geometry_version": GEOMETRY_VERSION,
        "profile": profile,
        "detection_settings": asdict(detection_settings),
        "frame_counts": {key: len(value) for key, value in exported.items()},
        "sequence_counts": {
            key: len({row["sequence_id"] for row in value})
            for key, value in exported.items()
        },
        "vehicle_counts": {
            key: sum(len(row["vehicle_annotations"]["entries"]) for row in value)
            for key, value in exported.items()
        },
        "signal_counts": {
            key: dict(
                Counter(
                    light["color"]
                    for row in value
                    for light in row["traffic_light_annotations"]
                )
            )
            for key, value in exported.items()
        },
        "source_manifest_sha256": _digest(directory / "manifest.jsonl"),
        "teacher_targets_sha256": _digest(teacher_path),
        "datasets": {key: _digest(target / f"{key}.jsonl") for key in exported},
        "meaning": "Development training annotations only. Geometry heuristics supervise vehicle journal targets and do not generate deployed language. Vehicle targets are unverified. Official test and pilot observations are excluded. Validation measures imitation of these targets unless separate factual reviews are supplied.",
    }
    write_json(target / "metadata.json", result)
    return result
