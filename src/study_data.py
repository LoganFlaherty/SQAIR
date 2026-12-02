"""Prepare reproducible DTLD partitions and identical model inputs."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.dtld_adapter import (
    DatasetReadError,
    _camera_suffix,
    decode_observation,
    load_observations,
)
from src.quality import measure_quality


def preprocess_frame(
    bgr: np.ndarray, max_size: tuple[int, int] = (1024, 512)
) -> np.ndarray:
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an eight bit BGR camera frame.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image.thumbnail(max_size, Image.Resampling.BICUBIC, reducing_gap=None)
    return np.asarray(image)


def pixel_hash(rgb: np.ndarray) -> str:
    digest = hashlib.sha256(str(rgb.shape).encode("ascii") + b"\0")
    digest.update(memoryview(np.ascontiguousarray(rgb)))
    return digest.hexdigest()


def _official_membership(path: Path, local_cities: set[str]) -> dict[str, set[str]]:
    with path.open(encoding="utf-8") as stream:
        images = json.load(stream)["images"]
    sequences = defaultdict(set)
    for image in images:
        suffix = _camera_suffix(image["image_path"])
        if suffix.parts[0] in local_cities:
            sequences["/".join(suffix.parts[:3])].add(suffix.as_posix())
    return dict(sequences)


def _sample_frames(
    groups: dict[str, list[dict]], count: int, rng: random.Random
) -> list[dict]:
    queues = {
        sequence: rng.sample(rows, len(rows)) for sequence, rows in groups.items()
    }
    selected = []
    while queues and len(selected) < count:
        for sequence in rng.sample(sorted(queues), len(queues)):
            selected.append(queues[sequence].pop())
            if not queues[sequence]:
                del queues[sequence]
            if len(selected) == count:
                break
    return selected


def build_manifest(
    data_root: Path,
    train_labels: Path,
    test_labels: Path,
    *,
    seed: int,
    pilot_count: int,
    development_count: int,
    test_count: int,
    review_count: int,
    extreme_count: int,
    max_size: tuple[int, int],
) -> tuple[list[dict], dict]:
    if min(pilot_count, development_count, test_count, review_count) < 1:
        raise ValueError(
            "Pilot, development, test and random review counts must be positive."
        )
    if (
        extreme_count < 0
        or extreme_count > 25
        or review_count + extreme_count > test_count
    ):
        raise ValueError(
            "Review counts must fit the test set, with at most 25 extremes."
        )
    observations = [item for item in load_observations(data_root) if item.exists]
    cities = {item.city for item in observations}
    train = _official_membership(train_labels, cities)
    test = _official_membership(test_labels, cities)
    conflicts = sorted(train.keys() & test.keys())
    grouped = {"train": defaultdict(list), "test": defaultdict(list)}
    excluded = defaultdict(list)
    seen = set()
    for observation in observations:
        sequence = observation.sequence_id
        relative_path = observation.relative_path
        if sequence in conflicts:
            continue
        if relative_path in train.get(sequence, ()):
            partition = "train"
        elif relative_path in test.get(sequence, ()):
            partition = "test"
        else:
            excluded["unlisted"].append(relative_path)
            continue
        try:
            bgr = decode_observation(observation)
        except DatasetReadError as error:
            excluded["decode_errors"].append(
                {"relative_path": relative_path, "error": str(error)}
            )
            continue
        rgb = preprocess_frame(bgr, max_size)
        input_hash = pixel_hash(rgb)
        if input_hash in seen:
            excluded["duplicates"].append(relative_path)
            continue
        seen.add(input_hash)
        grouped[partition][sequence].append(
            {
                "observation_id": observation.observation_id,
                "relative_path": relative_path,
                "city": observation.city,
                "sequence_id": sequence,
                "timestamp_raw": observation.timestamp_raw,
                "input_pixel_hash": input_hash,
                "input_size": [rgb.shape[1], rgb.shape[0]],
            }
        )

    rng = random.Random(seed)
    training = grouped["train"]
    pilot = {}
    pilot_candidates = rng.sample(sorted(training), len(training))
    selected_cities = set()
    minimum_sequences = min(4, pilot_count)
    while pilot_candidates:
        sequence = next(
            (
                key
                for key in pilot_candidates
                if training[key][0]["city"] not in selected_cities
            ),
            pilot_candidates[0],
        )
        pilot_candidates.remove(sequence)
        if (
            sum(map(len, training.values())) - len(training[sequence])
            < development_count
        ):
            continue
        selected_cities.add(training[sequence][0]["city"])
        pilot[sequence] = training.pop(sequence)
        if (
            len(pilot) >= minimum_sequences
            and sum(map(len, pilot.values())) >= pilot_count
        ):
            break
    groups = {"pilot": pilot, "development": training, "test": grouped["test"]}
    counts = {
        "pilot": pilot_count,
        "development": development_count,
        "test": test_count,
    }
    manifest = []
    for split, count in counts.items():
        rows = _sample_frames(groups[split], count, rng)
        if len(rows) != count:
            raise ValueError(f"Requested {count} {split} frames, found {len(rows)}.")
        for row in rows:
            row.update(
                split=split, review="development" if split == "development" else None
            )
        manifest.extend(rows)

    test_rows = [row for row in manifest if row["split"] == "test"]
    for row in rng.sample(test_rows, review_count):
        row["review"] = "random"
    by_id = {item.observation_id: item for item in observations}
    for row in manifest:
        rgb = preprocess_frame(
            decode_observation(by_id[row["observation_id"]]), max_size
        )
        if pixel_hash(rgb) != row["input_pixel_hash"]:
            raise ValueError(
                f"Input changed during preparation for {row['relative_path']}."
            )
        row["diagnostic_quality"] = asdict(measure_quality(rgb))
    _mark_extremes(test_rows, extreme_count)
    return manifest, {"conflicting_sequences": conflicts, **excluded}


def _mark_extremes(rows: list[dict], count: int) -> None:
    remaining = [row for row in rows if row["review"] is None]
    extremes = []
    for feature, direction in (
        ("dark_fraction", -1),
        ("bright_fraction", -1),
        ("laplacian_variance", 1),
        ("contrast_p90", 1),
    ):
        extremes.append(
            sorted(
                remaining,
                key=lambda row: (
                    direction * row["diagnostic_quality"][feature],
                    row["observation_id"],
                ),
            )
        )
    marked = 0
    for candidates in zip(*extremes):
        for row in candidates:
            if marked == count:
                return
            if row["review"] is None:
                row["review"] = "extreme"
                marked += 1
