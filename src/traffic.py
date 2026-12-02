"""Detect traffic objects and classify signal colors for learned journals."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from importlib.metadata import version
from time import perf_counter_ns

import numpy as np

from src.captioner import _from_pretrained, _without_advisories
from src.traffic_features import (
    LightColorThresholds,
    estimate_light_color,
    estimate_vehicle_proximity,
)

MODEL_ID = "PekingU/rtdetr_v2_r18vd"
REVISION = "5650961749fa93567c0d46fc7f43ea4f9e914107"
TASK_ID = "traffic_color_and_immediate_same_direction_proximity_v2"
VEHICLES = frozenset({"car", "bus", "truck", "motorbike", "motorcycle", "bicycle"})


@dataclass(frozen=True)
class TrafficSettings:
    detection_threshold: float = 0.5
    duplicate_iou: float = 0.7
    border_margin_fraction: float = 0.002
    close_height_fraction: float = 0.25
    medium_height_fraction: float = 0.10
    # These persisted fields preserve the calibrated detector profile identity.
    maximum_caption_lights: int = 6
    maximum_caption_vehicles: int = 3

    def __post_init__(self):
        if not 0 < self.detection_threshold <= 1 or not 0 < self.duplicate_iou <= 1:
            raise ValueError(
                "Detection and duplicate thresholds must be positive fractions."
            )
        if not 0 <= self.border_margin_fraction < 0.1:
            raise ValueError("The border margin must be a small nonnegative fraction.")
        if not 0 < self.medium_height_fraction < self.close_height_fraction <= 1:
            raise ValueError(
                "Apparent proximity thresholds must be increasing positive fractions."
            )
        if any(
            type(value) is not int or value < 1
            for value in (self.maximum_caption_lights, self.maximum_caption_vehicles)
        ):
            raise ValueError("Caption object limits must be positive integers.")


def _iou(left, right):
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection)


def interpret_detections(
    rgb: np.ndarray,
    detections: list[dict],
    settings: TrafficSettings,
    *,
    color_classifier=None,
) -> dict:
    """Use only pixels and predicted boxes to form explicit traffic observations."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 3
    ):
        raise ValueError(
            "Traffic observation requires a uint8 RGB scene at least three pixels wide and high."
        )
    height, width = rgb.shape[:2]
    retained = []
    for detection in sorted(detections, key=lambda row: row["score"], reverse=True):
        name, score, box = detection["class_name"], detection["score"], detection["box"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Detection scores must be finite fractions.")
        if len(box) != 4 or not all(math.isfinite(value) for value in box):
            raise ValueError("Detection boxes must contain four finite coordinates.")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Detection boxes must have positive area.")
        if (
            name not in VEHICLES | {"traffic light"}
            or score < settings.detection_threshold
        ):
            continue
        clipped = [
            max(0.0, min(float(value), bound))
            for value, bound in zip(box, (width, height, width, height), strict=True)
        ]
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            continue
        group = "light" if name == "traffic light" else "vehicle"
        if any(
            previous["group"] == group
            and _iou(clipped, previous["box"]) >= settings.duplicate_iou
            for previous in retained
        ):
            continue
        retained.append(
            {"class_name": name, "score": float(score), "box": clipped, "group": group}
        )
    lights, vehicles, color_crops = [], [], []
    for detection in retained:
        box = detection["box"]
        normalized = [
            value / bound
            for value, bound in zip(box, (width, height, width, height), strict=True)
        ]
        normalized = tuple(
            0.0
            if index < 2 and value <= settings.border_margin_fraction
            else 1.0
            if index >= 2 and value >= 1 - settings.border_margin_fraction
            else value
            for index, value in enumerate(normalized)
        )
        proximity = estimate_vehicle_proximity(
            normalized,
            close_height_fraction=settings.close_height_fraction,
            medium_height_fraction=settings.medium_height_fraction,
        )
        details = {key: detection[key] for key in ("class_name", "score", "box")}
        details["image_side"] = proximity.image_side
        if detection["group"] == "light":
            x1, y1 = math.floor(box[0]), math.floor(box[1])
            x2, y2 = math.ceil(box[2]), math.ceil(box[3])
            crop = rgb[y1:y2, x1:x2]
            if color_classifier is None:
                estimate = estimate_light_color(crop)
                details.update(color=estimate.color, color_evidence=asdict(estimate))
            else:
                color_crops.append(crop)
            lights.append(details)
        else:
            details["proximity"] = asdict(proximity)
            vehicles.append(details)
    if color_classifier is not None and lights:
        estimates = color_classifier.predict_crops(color_crops)
        if len(estimates) != len(lights):
            raise ValueError(
                "The learned classifier must return one result for every lamp crop."
            )
        for details, estimate in zip(lights, estimates, strict=True):
            details.update(color=estimate.color, color_evidence=asdict(estimate))
    lights.sort(key=lambda row: (row["box"][0], row["box"][1]))
    vehicles.sort(key=lambda row: row["proximity"]["height_fraction"], reverse=True)
    return {"traffic_lights": lights, "vehicles": vehicles}


class TrafficCaptioner:
    def __init__(
        self,
        settings: TrafficSettings | None = None,
        *,
        color_directory=None,
        detector_directory=None,
        memory_format: str = "contiguous",
    ):
        started = perf_counter_ns()
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        with _without_advisories(
            "torch.distributed.elastic.multiprocessing.redirects",
            ("NOTE: Redirects are currently not supported in Windows or MacOs.",),
        ):
            import torch
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
        self._torch = torch
        if memory_format not in {"contiguous", "channels_last"}:
            raise ValueError("Choose a supported detector tensor memory format.")
        self.memory_format = memory_format
        self.settings = settings or TrafficSettings()
        torch.set_num_threads(6)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        checkpoint = {
            "revision": REVISION,
            "cache_dir": "models/huggingface/hub",
            "local_files_only": False,
            "trust_remote_code": False,
        }
        self.detector_digest = None
        if detector_directory is not None:
            from pathlib import Path

            detector_directory = Path(detector_directory)
            self.detector_digest = hashlib.sha256(
                (detector_directory / "model.safetensors").read_bytes()
            ).hexdigest()
            self.processor = AutoImageProcessor.from_pretrained(
                detector_directory, local_files_only=True, trust_remote_code=False
            )
            self.model = AutoModelForObjectDetection.from_pretrained(
                detector_directory,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
            ).eval()
            if (
                self.model.config.model_type != "rt_detr_v2"
                or self.model.config.id2label.get(9) != "traffic light"
            ):
                raise ValueError(
                    "The adapted detector must preserve the traffic and vehicle class mapping."
                )
        else:
            self.processor = _from_pretrained(
                AutoImageProcessor.from_pretrained, MODEL_ID, checkpoint
            )
            self.model = _from_pretrained(
                AutoModelForObjectDetection.from_pretrained,
                MODEL_ID,
                checkpoint,
                dtype=torch.float32,
            ).eval()
        if memory_format == "channels_last":
            self.model.to(memory_format=torch.channels_last)
        self.detector_profile_hash = hashlib.sha256(
            json.dumps(
                {
                    "model_id": MODEL_ID,
                    "revision": REVISION,
                    "weights": self.detector_digest,
                    "settings": asdict(self.settings),
                    "processor": self.processor.to_dict(),
                    "labels": self.model.config.id2label,
                    "torch": str(torch.__version__),
                    "transformers": version("transformers"),
                    "input": "original_rgb",
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.color_classifier = None
        if color_directory is not None:
            from src.color_training import LearnedColorClassifier

            self.color_classifier = LearnedColorClassifier(color_directory)
            color_profile = self.color_classifier.profile.get("detector_profile_hash")
            if (
                color_profile is not None
                and color_profile != self.detector_profile_hash
            ):
                raise ValueError(
                    "The color classifier was calibrated with a different detector."
                )
        self.load_ns = perf_counter_ns() - started

    def _detect(
        self,
        rgb: np.ndarray,
        *,
        threshold: float | None = None,
        size: int | None = None,
    ):
        started = perf_counter_ns()
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 3
        ):
            raise ValueError(
                "Traffic observation requires a uint8 RGB scene at least three pixels wide and high."
            )
        options = {"size": {"height": size, "width": size}} if size else {}
        inputs = self.processor(
            images=np.array(rgb, copy=True), return_tensors="pt", **options
        )
        if self.memory_format == "channels_last":
            inputs["pixel_values"] = inputs["pixel_values"].contiguous(
                memory_format=self._torch.channels_last
            )
        processed = perf_counter_ns()
        with self._torch.inference_mode():
            outputs = self.model(**inputs)
            detections = self.processor.post_process_object_detection(
                outputs,
                threshold=(
                    self.settings.detection_threshold
                    if threshold is None
                    else threshold
                ),
                target_sizes=[rgb.shape[:2]],
            )[0]
        inferred = perf_counter_ns()
        predictions = [
            {
                "class_name": self.model.config.id2label[label],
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
        return inputs, predictions, started, processed, inferred

    def observe(self, rgb: np.ndarray) -> dict:
        _, predictions, _, _, _ = self._detect(rgb)
        return interpret_detections(
            rgb,
            predictions,
            self.settings,
            color_classifier=self.color_classifier,
        )

    def observe_with_signal_candidates(
        self, rgb: np.ndarray, *, minimum_score: float
    ) -> tuple[dict, list[dict]]:
        """Retain weaker signal candidates from the same scene inference."""
        _, predictions, _, _, _ = self._detect(
            rgb, threshold=min(self.settings.detection_threshold, minimum_score)
        )
        observation = interpret_detections(
            rgb,
            predictions,
            self.settings,
            color_classifier=self.color_classifier,
        )
        candidates = [
            row
            for row in predictions
            if row["class_name"] == "traffic light" and row["score"] >= minimum_score
        ]
        return observation, candidates

    def metadata(self) -> dict:
        return {
            "task_id": TASK_ID,
            "model_id": MODEL_ID,
            "revision": REVISION,
            "device": "cpu",
            "dtype": "float32",
            "memory_format": self.memory_format,
            "settings": asdict(self.settings),
            "color_thresholds": asdict(LightColorThresholds()),
            "processor": self.processor.to_dict(),
            "threads": self._torch.get_num_threads(),
            "interop_threads": self._torch.get_num_interop_threads(),
            "torch": str(self._torch.__version__),
            "transformers": version("transformers"),
            "load_ns": self.load_ns,
            "detector_weights_sha256": self.detector_digest,
            "detector_profile_hash": self.detector_profile_hash,
            "learned_color": self.color_classifier.profile
            if self.color_classifier is not None
            else None,
        }
