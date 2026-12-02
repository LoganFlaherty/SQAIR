"""Prepare image and geometry inputs separately from journal supervision."""

from __future__ import annotations

from pathlib import Path

import torch

from src.experiment import read_json, write_json, write_jsonl
from src.journal_data import TASK_ID


def journal_target(example: dict) -> str:
    lights = [
        row["color"].replace("_", " and ")
        for row in example["traffic_light_annotations"]
        if row["color"] != "unknown"
    ]
    words = []
    for entry in example["vehicle_annotations"]["entries"][:3]:
        text = f"{entry['vehicle_id']} {entry['lane_label'].lower()}"
        if entry["risk_flag"]:
            text += f", {entry['risk_flag']} risk"
        if entry["relative_ahead_of"] is not None:
            text += f", in front of vehicle {entry['relative_ahead_of']}"
        words.append(text)
    return f"Lights: {', '.join(lights[:4]) or 'unresolved'}. Nearby vehicles: {'; '.join(words) or 'unresolved'}."


def prepare_journal_training(
    study, directory: Path, *, output_directory: Path | None = None
):
    import cv2

    from src.color_training import LearnedColorClassifier
    from src.dtld_adapter import decode_observation
    from src.evaluate import read_jsonl
    from src.focused_workflow import _digest, _prepared
    from src.journal_runtime import serialize_observation
    from src.study_data import pixel_hash
    from src.traffic import TrafficSettings, interpret_detections
    from src.vehicle_geometry import GeometryFilter

    _prepared(study, directory)
    target = output_directory or directory / "journal_training"
    if target.exists():
        raise ValueError("Use a new directory for revised journal training inputs.")
    annotation_directory = directory / "journal_annotations"
    annotation_metadata = read_json(annotation_directory / "metadata.json")
    teacher_path = directory / "detector" / "teacher_targets.jsonl"
    if _digest(teacher_path) != annotation_metadata["teacher_targets_sha256"]:
        raise ValueError("The cached detector inputs changed after annotation export.")
    sources = {row["observation_id"]: row for row in read_jsonl(teacher_path)}
    observations = study._inventory()
    settings = annotation_metadata["profile"]["settings"]
    filtering = GeometryFilter(
        **{name: settings[name] for name in GeometryFilter.__dataclass_fields__}
    )
    classifier = LearnedColorClassifier(
        Path(annotation_metadata["profile"]["color_directory"])
    )
    torch.set_num_threads(6)
    output = {}
    for split in ("train", "validation"):
        path = annotation_directory / f"{split}.jsonl"
        if _digest(path) != annotation_metadata["datasets"][split]:
            raise ValueError("The journal annotation dataset changed.")
        examples = []
        for example in read_jsonl(path):
            rgb = cv2.cvtColor(
                decode_observation(observations[example["observation_id"]]),
                cv2.COLOR_BGR2RGB,
            )
            if pixel_hash(rgb) != example["input_pixel_hash"]:
                raise ValueError("A journal training scene changed.")
            height, width = rgb.shape[:2]
            perception = interpret_detections(
                rgb,
                sources[example["observation_id"]]["teacher_predictions"],
                TrafficSettings(),
                color_classifier=classifier,
            )
            raw = {
                "vehicles": filtering.apply(perception["vehicles"], (width, height)),
                "traffic_lights": [
                    {key: row[key] for key in ("class_name", "score", "box", "color")}
                    for row in perception["traffic_lights"]
                ],
            }
            examples.append(
                {
                    **example,
                    "detector_input": raw,
                    "language_input": serialize_observation(raw, (width, height)),
                    "target_text": journal_target(example),
                    "context_supervision": "Traffic flow and median judgments require image context review. Geometry targets alone do not establish them.",
                }
            )
            if len(examples) % 50 == 0:
                print(f"{split} prepared {len(examples)} journal examples.", flush=True)
        write_jsonl(target / f"{split}.jsonl", examples)
        output[split] = len(examples)
    metadata = {
        "task_id": TASK_ID,
        "frame_counts": output,
        "geometry_filter": {
            name: settings[name] for name in GeometryFilter.__dataclass_fields__
        },
        "annotation_metadata_sha256": _digest(annotation_directory / "metadata.json"),
        "datasets": {split: _digest(target / f"{split}.jsonl") for split in output},
        "supervision": "Automatic vehicle geometry targets and DTLD signal reference targets. Images and predicted filtered geometry are model inputs. Targets are excluded from generation prompts. Traffic flow context has no new human review labels.",
        "meaning": "Training preparation uses cached detector predictions and fresh predicted color crops. Reference colors appear only in targets. Pilot and test inputs are excluded.",
    }
    write_json(target / "metadata.json", metadata)
    return metadata
