"""Validate journal training inputs and cache original scene image features."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.evaluate import read_jsonl
from src.experiment import read_json, write_json, write_jsonl
from src.journal_data import TASK_ID
from src.journal_fusion import (
    FEATURE_VERSION,
    load_image_encoder,
    scene_features,
)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _training_rows(directory):
    data = directory / "journal_training"
    metadata = read_json(data / "metadata.json")
    if metadata.get("task_id") != TASK_ID:
        raise ValueError("Use the prepared journal image and geometry dataset.")
    rows = {}
    for split in ("train", "validation"):
        path = data / f"{split}.jsonl"
        if _digest(path) != metadata["datasets"][split]:
            raise ValueError("The journal training data changed.")
        rows[split] = read_jsonl(path)
        if not rows[split] or any(row["split"] != split for row in rows[split]):
            raise ValueError("The journal dataset split is inconsistent.")
    if {row["sequence_id"] for row in rows["train"]} & {
        row["sequence_id"] for row in rows["validation"]
    }:
        raise ValueError("Journal training and validation sequences must be disjoint.")
    return rows, metadata


def prepare_single_features(
    study, directory: Path, *, output_directory: Path | None = None
):
    import cv2

    from src.dtld_adapter import decode_observation
    from src.focused_workflow import _prepared
    from src.study_data import pixel_hash

    _prepared(study, directory)
    rows, _ = _training_rows(directory)
    target = output_directory or directory / "journal_single" / "features"
    if target.exists():
        raise ValueError("Use a new directory for a revised scene feature cache.")
    torch.set_num_threads(6)
    encoder = load_image_encoder()
    observations = study._inventory()
    combined = rows["train"] + rows["validation"]
    batches = []
    for offset in range(0, len(combined), 16):
        images = []
        for row in combined[offset : offset + 16]:
            rgb = cv2.cvtColor(
                decode_observation(observations[row["observation_id"]]),
                cv2.COLOR_BGR2RGB,
            )
            if pixel_hash(rgb) != row["input_pixel_hash"]:
                raise ValueError("A scene changed before journal feature extraction.")
            images.append(rgb)
        batches.append(scene_features(encoder, images).numpy())
        print(
            f"Scene image features {min(offset + 16, len(combined))}/{len(combined)}.",
            flush=True,
        )
    target.mkdir(parents=True)
    np.savez_compressed(target / "features.npz", features=np.concatenate(batches))
    write_jsonl(
        target / "inputs.jsonl",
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
            for row in combined
        ],
    )
    metadata = {
        "task_id": TASK_ID,
        "feature_version": FEATURE_VERSION,
        "training_data_sha256": _digest(
            directory / "journal_training" / "metadata.json"
        ),
        "features_sha256": _digest(target / "features.npz"),
        "inputs_sha256": _digest(target / "inputs.jsonl"),
        "frame_counts": {split: len(value) for split, value in rows.items()},
        "meaning": "Frozen pretrained image features from original development scene pixels only. Annotations and journal targets do not enter image encoding. Runtime computes fresh image features for each selected observation.",
    }
    write_json(target / "metadata.json", metadata)
    return metadata
