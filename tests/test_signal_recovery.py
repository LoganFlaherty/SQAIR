from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from src.signal_recovery import SignalRecovery
from src.traffic import TrafficSettings
from src.vehicle_geometry import GeometryFilter


@dataclass(frozen=True)
class Color:
    color: str
    predicted_state: str = "unknown"


class Classifier:
    def predict_crops(self, crops):
        self.crops = crops
        return [Color("red" if crop[0, 0, 0] else "green") for crop in crops]


class Perception:
    settings = TrafficSettings()

    def __init__(self):
        self.calls = []
        self.color_classifier = Classifier()
        self.predictions = [
            {"class_name": "traffic light", "box": [30, 10, 35, 25], "score": 0.64},
            {"class_name": "traffic light", "box": [30, 10, 35, 25], "score": 0.40},
            {"class_name": "traffic light", "box": [45, 10, 50, 25], "score": 0.41},
            {"class_name": "traffic light", "box": [60, 10, 65, 25], "score": 0.9},
            {"class_name": "traffic light", "box": [1, 10, 5, 25], "score": 0.9},
            {"class_name": "car", "box": [10, 10, 25, 25], "score": 0.9},
        ]

    def _detect(self, rgb, **options):
        self.calls.append((rgb, options))
        return None, self.predictions, None, None, None


def _scene():
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[15:30, 90:95] = (255, 0, 0)
    rgb[15:30, 105:110] = (0, 255, 0)
    candidates = [
        {"class_name": "traffic light", "box": [90, 15, 95, 30], "score": 0.31},
        {"class_name": "traffic light", "box": [105, 15, 110, 30], "score": 0.29},
    ]
    return rgb, {"vehicles": [], "traffic_lights": []}, candidates


def test_recovery_maps_original_pixels_and_requires_corroboration_without_duplicates():
    rgb, observation, candidates = _scene()
    detector = Perception()
    result, audit = SignalRecovery().recover(
        detector,
        rgb,
        observation,
        candidates,
        deadline_ns=perf_counter_ns() + 1_000_000_000,
    )
    assert [row["box"] for row in result["traffic_lights"]] == [
        [90, 15, 95, 30],
        [105, 15, 110, 30],
    ]
    assert [row["color"] for row in result["traffic_lights"]] == ["red", "green"]
    assert [row["scene_score"] for row in audit["recovered"]] == [0.31, 0.29]
    assert audit["attempted"] and audit["corroborated"] == 2
    assert audit["crop_bounds"] == [60, 5, 140, 55]
    assert detector.calls[0][0].shape == (50, 80, 3)
    assert detector.calls[0][1] == {"threshold": 0.35, "size": 384}
    assert [crop.shape for crop in detector.color_classifier.crops] == [(15, 5, 3)] * 2
    assert observation["traffic_lights"] == []


def test_lower_height_cutoff_includes_bmw_without_retaining_distant_cars():
    rows = [
        {
            "class_name": "car",
            "score": 0.93365,
            "box": [436.60, 389.69, 570.25, 470.61],
        },
        {"class_name": "car", "score": 0.9, "box": [291.68, 399.32, 392.67, 452.32]},
    ]
    assert not GeometryFilter(minimum_height_fraction=0.08).apply(rows, (2048, 1024))
    assert GeometryFilter().apply(rows, (2048, 1024)) == [rows[0]]
