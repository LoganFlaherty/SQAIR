from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from src import traffic_training_data as training_data
from src.dtld_adapter import Observation
from src.study_data import pixel_hash, preprocess_frame


def _fixture(tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text("{}", encoding="utf-8")
    observations, pixels = {}, {}
    groups = [
        ("pilot", "pilot"),
        ("test", "test"),
        *[(f"development{index}", "development") for index in range(4)],
    ]
    source = []
    number = 0
    for sequence, split in groups:
        for frame in range(2):
            key = f"{sequence}_{frame}"
            path = tmp_path / f"{key}.tiff"
            path.write_bytes(key.encode())
            state = training_data.STATES[number % len(training_data.STATES)]
            objects = (
                {
                    "x": 1,
                    "y": 1,
                    "w": 4,
                    "h": 5,
                    "attributes": {"state": state},
                    "track_id": f"track{sequence}",
                    "unique_id": number,
                },
            )
            observations[key] = Observation(
                key,
                path.name,
                path,
                labels,
                "City",
                "route",
                sequence,
                str(number),
                objects,
            )
            pixels[key] = np.full(
                (10, 12, 3), (number + 1, number + 20, number + 40), dtype=np.uint8
            )
            if frame == 0:
                rgb = preprocess_frame(pixels[key], (6, 5))
                source.append(
                    {
                        "observation_id": key,
                        "relative_path": path.name,
                        "sequence_id": sequence,
                        "split": split,
                        "input_pixel_hash": pixel_hash(rgb),
                        "input_size": [rgb.shape[1], rgb.shape[0]],
                        "review": "random" if split == "test" else None,
                    }
                )
            number += 1
    source_path = tmp_path / "source_manifest.jsonl"
    source_path.write_text("fixture", encoding="utf-8")
    study = SimpleNamespace(
        _manifest=lambda: source,
        _inventory=lambda: observations,
        seed=17,
        max_size=(6, 5),
        manifest_path=source_path,
    )
    return study, source, observations, pixels


def test_partitions_preserve_held_out_membership_and_group_neighboring_frames(tmp_path):
    study, source, observations, _ = _fixture(tmp_path)
    original = deepcopy(source)
    rows = training_data.partition_observations(source, observations, seed=study.seed)
    reversed_rows = training_data.partition_observations(
        list(reversed(source)),
        dict(reversed(list(observations.items()))),
        seed=study.seed,
    )
    assert rows == reversed_rows
    assert source == original
    assert {row["observation_id"] for row in rows if row["split"] == "pilot"} == {
        "pilot_0"
    }
    assert {row["observation_id"] for row in rows if row["split"] == "test"} == {
        "test_0"
    }
    assert len([row for row in rows if row["split"] == "train"]) == 6
    assert len([row for row in rows if row["split"] == "validation"]) == 2
    for sequence in {row["sequence_id"] for row in rows}:
        assert (
            len({row["split"] for row in rows if row["sequence_id"] == sequence}) == 1
        )
