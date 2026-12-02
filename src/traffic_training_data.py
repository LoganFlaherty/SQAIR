"""Prepare original signal crops with driving sequences kept in separate partitions."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
from PIL import Image

from src.dtld_adapter import DatasetReadError, Observation, decode_observation
from src.experiment import write_json, write_jsonl
from src.study_data import pixel_hash, preprocess_frame

if TYPE_CHECKING:
    from src.workflow import Study

STATES = ("red", "yellow", "green", "red_yellow", "off", "unknown")
SPLITS = ("train", "validation", "pilot", "test")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def partition_observations(
    manifest_rows: Sequence[dict],
    observations: Mapping[str, Observation],
    *,
    seed: int,
    validation_fraction: float = 0.25,
) -> list[dict]:
    """Reuse held out membership and repartition development sequences for training."""
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError(
            "Validation fraction must be finite and strictly between zero and one."
        )
    selected = {}
    source_splits = {}
    for row in manifest_rows:
        key, sequence, split = row["observation_id"], row["sequence_id"], row["split"]
        if key in selected or split not in {"pilot", "development", "test"}:
            raise ValueError(
                "The source manifest must contain unique observations and known partitions."
            )
        if key not in observations or observations[key].sequence_id != sequence:
            raise ValueError(
                "The source manifest does not match the available observation inventory."
            )
        if sequence in source_splits and source_splits[sequence] != split:
            raise ValueError("A source sequence appears in multiple partitions.")
        selected[key] = row
        source_splits[sequence] = split
    development = sorted(
        key for key, split in source_splits.items() if split == "development"
    )
    if len(development) < 2:
        raise ValueError("Training requires at least two development sequences.")
    validation_count = min(
        len(development) - 1, max(1, math.floor(len(development) * validation_fraction))
    )
    validation_sequences = set(
        random.Random(seed).sample(development, validation_count)
    )
    output = []
    for key, observation in sorted(observations.items()):
        source_split = source_splits.get(observation.sequence_id)
        if (
            source_split is None
            or source_split in {"pilot", "test"}
            and key not in selected
        ):
            continue
        if source_split == "development":
            split = (
                "validation"
                if observation.sequence_id in validation_sequences
                else "train"
            )
        else:
            split = source_split
        row = {
            "observation_id": key,
            "relative_path": observation.relative_path,
            "sequence_id": observation.sequence_id,
            "city": observation.city,
            "timestamp_raw": observation.timestamp_raw,
            "source_partition": source_split,
            "split": split,
            "source_label_file": str(observation.label_file.resolve()),
        }
        if key in selected:
            row["selection_input_pixel_hash"] = selected[key]["input_pixel_hash"]
            row["selection_input_size"] = selected[key]["input_size"]
            if split in {"pilot", "test"}:
                row["input_pixel_hash"] = selected[key]["input_pixel_hash"]
                row["input_size"] = selected[key]["input_size"]
                row["input_pixel_hash_kind"] = "source_selection_rgb"
            row["review"] = selected[key].get("review")
        output.append(row)
    return sorted(
        output, key=lambda row: (SPLITS.index(row["split"]), row["relative_path"])
    )


def _crop_box(
    label: dict, width: int, height: int, minimum_size: int
) -> tuple[list[float], list[int]] | None:
    values = [label.get(key) for key in ("x", "y", "w", "h")]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        return None
    x, y, box_width, box_height = values
    if box_width <= 0 or box_height <= 0:
        return None
    original = [float(x), float(y), float(x + box_width), float(y + box_height)]
    if not all(math.isfinite(value) for value in original):
        return None
    clipped = [
        max(0, min(math.floor(original[0]), width)),
        max(0, min(math.floor(original[1]), height)),
        max(0, min(math.ceil(original[2]), width)),
        max(0, min(math.ceil(original[3]), height)),
    ]
    if clipped[2] - clipped[0] < minimum_size or clipped[3] - clipped[1] < minimum_size:
        return None
    return original, clipped


def prepare_training_data(
    study: Study,
    output_dir: Path,
    *,
    validation_fraction: float = 0.25,
    minimum_crop_size: int = 3,
) -> dict:
    """Export supervised training crops while leaving pilot and test pixels unopened."""
    if type(minimum_crop_size) is not int or minimum_crop_size < 1:
        raise ValueError("Minimum crop size must be a positive integer.")
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Use an empty output directory for focused training preparation."
        )
    source_manifest = study._manifest()
    observations = {
        key: value for key, value in study._inventory().items() if value.exists
    }
    membership = partition_observations(
        source_manifest,
        observations,
        seed=study.seed,
        validation_fraction=validation_fraction,
    )
    label_hashes = {
        path: _digest(Path(path))
        for path in sorted({row["source_label_file"] for row in membership})
    }
    protected_hashes = {
        row["input_pixel_hash"]
        for row in source_manifest
        if row["split"] in {"pilot", "test"}
    }
    seen_frames, seen_crops = {}, {}
    manifest, crops, exclusions = [], [], []
    output_dir.mkdir(parents=True, exist_ok=True)
    for row in membership:
        row["source_label_sha256"] = label_hashes[row["source_label_file"]]
        if row["split"] in {"pilot", "test"}:
            manifest.append(row)
            continue
        observation = observations[row["observation_id"]]
        try:
            bgr = decode_observation(observation)
        except DatasetReadError as error:
            exclusions.append(
                {
                    "observation_id": observation.observation_id,
                    "reason": "decode_error",
                    "error": str(error),
                }
            )
            continue
        selection_hash = pixel_hash(preprocess_frame(bgr, study.max_size))
        if (
            "selection_input_pixel_hash" in row
            and row["selection_input_pixel_hash"] != selection_hash
        ):
            raise ValueError(
                "Source pixels changed for an observation in the original manifest."
            )
        if selection_hash in protected_hashes:
            exclusions.append(
                {
                    "observation_id": observation.observation_id,
                    "reason": "matches_protected_input",
                }
            )
            continue
        if selection_hash in seen_frames:
            exclusions.append(
                {
                    "observation_id": observation.observation_id,
                    "reason": "duplicate_input",
                    "first_observation_id": seen_frames[selection_hash],
                }
            )
            continue
        seen_frames[selection_hash] = observation.observation_id
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        digest = pixel_hash(rgb)
        height, width = rgb.shape[:2]
        row.update(
            input_pixel_hash=digest,
            input_pixel_hash_kind="original_rgb",
            input_size=[width, height],
            source_file_sha256=_digest(observation.file_path),
        )
        manifest.append(row)
        for index, label in enumerate(observation.labels):
            attributes = label.get("attributes", {})
            state = attributes.get("state") if isinstance(attributes, Mapping) else None
            box = _crop_box(label, width, height, minimum_crop_size)
            if state not in STATES or box is None:
                exclusions.append(
                    {
                        "observation_id": observation.observation_id,
                        "object_index": index,
                        "reason": "invalid_state_or_crop",
                    }
                )
                continue
            original, clipped = box
            x1, y1, x2, y2 = clipped
            pixels = rgb[y1:y2, x1:x2]
            crop_hash = pixel_hash(pixels)
            if crop_hash in seen_crops and seen_crops[crop_hash] != row["split"]:
                exclusions.append(
                    {
                        "observation_id": observation.observation_id,
                        "object_index": index,
                        "reason": "crop_matches_another_partition",
                    }
                )
                continue
            seen_crops[crop_hash] = row["split"]
            crop_id = hashlib.sha256(
                f"{observation.observation_id}\0{index}\0{crop_hash}".encode()
            ).hexdigest()
            crop_path = Path("crops") / row["split"] / f"{crop_id}.png"
            target = output_dir / crop_path
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(target)
            crops.append(
                {
                    "crop_id": crop_id,
                    "crop_path": crop_path.as_posix(),
                    "state": state,
                    "split": row["split"],
                    "observation_id": observation.observation_id,
                    "sequence_id": observation.sequence_id,
                    "relative_path": observation.relative_path,
                    "timestamp_raw": observation.timestamp_raw,
                    "track_id": label.get("track_id"),
                    "unique_id": label.get("unique_id"),
                    "object_index": index,
                    "box": clipped,
                    "original_box": original,
                    "clipped": original[0] < 0
                    or original[1] < 0
                    or original[2] > width
                    or original[3] > height,
                    "input_pixel_hash": digest,
                    "crop_pixel_hash": crop_hash,
                    "crop_size": [x2 - x1, y2 - y1],
                    "crop_file_sha256": _digest(target),
                    "source_label_file": row["source_label_file"],
                    "source_label_sha256": row["source_label_sha256"],
                }
            )
    if any(
        not any(row["split"] == split for row in crops)
        for split in ("train", "validation")
    ):
        raise ValueError(
            "Both training and validation require at least one eligible signal crop."
        )
    manifest_path, crop_manifest_path = (
        output_dir / "manifest.jsonl",
        output_dir / "crops.jsonl",
    )
    write_jsonl(manifest_path, manifest)
    write_jsonl(crop_manifest_path, crops)
    write_jsonl(output_dir / "exclusions.jsonl", exclusions)
    payload = {
        "source_manifest": _digest(study.manifest_path),
        "manifest": _digest(manifest_path),
        "crop_manifest": _digest(crop_manifest_path),
        "source_labels": label_hashes,
        "seed": study.seed,
        "validation_fraction": validation_fraction,
        "minimum_crop_size": minimum_crop_size,
        "states": list(STATES),
        "frame_counts": {
            split: sum(row["split"] == split for row in manifest) for split in SPLITS
        },
        "sequence_counts": {
            split: len(
                {row["sequence_id"] for row in manifest if row["split"] == split}
            )
            for split in SPLITS
        },
        "crop_counts": {
            split: dict(Counter(row["state"] for row in crops if row["split"] == split))
            for split in ("train", "validation")
        },
        "exclusion_count": len(exclusions),
        "meaning": "A separate supervised traffic task uses the original development sequences for training and validation. Original pilot and test observation membership is retained. Their pixels are not decoded during preparation. DTLD labels supply supervised signal states. Labels are never runtime inputs. Exact duplicate inputs and cross partition duplicate crops are excluded.",
    }
    write_json(output_dir / "preparation.json", payload)
    return payload
