"""Recover small signals using corroborated scene and road crop detections."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from time import perf_counter_ns

import numpy as np

from src.traffic import _iou, interpret_detections


@dataclass(frozen=True)
class SignalRecovery:
    bounds: tuple[float, float, float, float] = (0.30, 0.05, 0.70, 0.55)
    input_size: int = 384
    minimum_scene_score: float = 0.20
    minimum_crop_score: float = 0.35
    minimum_agreement_iou: float = 0.30
    minimum_remaining_ns: int = 550_000_000

    def __post_init__(self):
        if (
            len(self.bounds) != 4
            or any(
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
                for value in self.bounds
            )
            or self.bounds[0] >= self.bounds[2]
            or self.bounds[1] >= self.bounds[3]
        ):
            raise ValueError("The signal crop requires valid image fractions.")
        for value in (
            self.minimum_scene_score,
            self.minimum_crop_score,
            self.minimum_agreement_iou,
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 < value <= 1
            ):
                raise ValueError(
                    "Signal recovery thresholds must be positive fractions."
                )
        if (
            type(self.input_size) is not int
            or not 128 <= self.input_size <= 640
            or self.input_size % 32
            or type(self.minimum_remaining_ns) is not int
            or self.minimum_remaining_ns < 1
        ):
            raise ValueError(
                "Signal recovery requires a supported size and time budget."
            )

    def crop_bounds(self, rgb: np.ndarray) -> tuple[int, int, int, int]:
        height, width = rgb.shape[:2]
        return tuple(
            round(value * bound)
            for value, bound in zip(
                self.bounds, (width, height, width, height), strict=True
            )
        )

    def warmup(self, perception, rgb: np.ndarray):
        left, top, right, bottom = self.crop_bounds(rgb)
        perception._detect(
            rgb[top:bottom, left:right],
            threshold=self.minimum_crop_score,
            size=self.input_size,
        )

    def recover(
        self,
        perception,
        rgb: np.ndarray,
        observation: dict,
        candidates: list[dict],
        *,
        deadline_ns: int,
    ) -> tuple[dict, dict]:
        started = perf_counter_ns()
        audit = {
            "settings": asdict(self),
            "attempted": False,
            "recovered": [],
            "elapsed_ns": 0,
        }
        if any(
            row.get("color", "unknown") != "unknown"
            for row in observation["traffic_lights"]
        ):
            return observation, audit | {"reason": "scene_color_resolved"}
        if not candidates:
            return observation, audit | {"reason": "no_scene_candidates"}
        if deadline_ns - started < self.minimum_remaining_ns:
            return observation, audit | {"reason": "insufficient_budget"}
        left, top, right, bottom = self.crop_bounds(rgb)
        if min(right - left, bottom - top) < 3:
            return observation, audit | {"reason": "crop_too_small"}
        _, predictions, _, _, _ = perception._detect(
            rgb[top:bottom, left:right],
            threshold=self.minimum_crop_score,
            size=self.input_size,
        )
        mapped, scene_matches, evidence = [], [], []
        for row in sorted(predictions, key=lambda row: row["score"], reverse=True):
            if (
                row["class_name"] != "traffic light"
                or row["score"] < self.minimum_crop_score
            ):
                continue
            x1, y1, x2, y2 = row["box"]
            if not all(math.isfinite(value) for value in row["box"]):
                continue
            if x1 <= 1 or y1 <= 1 or x2 >= right - left - 1 or y2 >= bottom - top - 1:
                continue
            box = [x1 + left, y1 + top, x2 + left, y2 + top]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            matches = [
                (_iou(box, candidate["box"]), candidate)
                for candidate in candidates
                if candidate["class_name"] == "traffic light"
                and candidate["score"] >= self.minimum_scene_score
            ]
            overlap, scene = max(matches, key=lambda match: match[0], default=(0, None))
            if overlap < self.minimum_agreement_iou:
                continue
            if any(
                _iou(box, other["box"]) >= perception.settings.duplicate_iou
                for other in mapped
            ):
                continue
            mapped.append(row | {"box": box})
            scene_matches.append(scene)
            evidence.append(
                {
                    "box": box,
                    "scene_score": scene["score"],
                    "scene_box": scene["box"],
                    "crop_score": row["score"],
                    "agreement_iou": overlap,
                }
            )
        recovered = interpret_detections(
            rgb,
            mapped,
            replace(perception.settings, detection_threshold=self.minimum_crop_score),
            color_classifier=perception.color_classifier,
        )["traffic_lights"]
        scene_colors = interpret_detections(
            rgb,
            scene_matches,
            replace(perception.settings, detection_threshold=self.minimum_scene_score),
            color_classifier=perception.color_classifier,
        )["traffic_lights"]
        for row in recovered:
            proof = next(proof for proof in evidence if proof["box"] == row["box"])
            scene = next(
                (other for other in scene_colors if other["box"] == proof["scene_box"]),
                None,
            )
            proof["color_source"] = (
                "crop" if row["color"] != "unknown" else "unresolved"
            )
            proof["crop_color_evidence"] = row["color_evidence"]
            proof["scene_color_evidence"] = scene["color_evidence"] if scene else None
            if scene is None or scene["color"] == "unknown":
                continue
            if row["color"] not in {"unknown", scene["color"]}:
                row["color"] = "unknown"
                row["color_evidence"] = {
                    "color": "unknown",
                    "reason": "Scene and crop colors disagree.",
                }
                proof["color_source"] = "conflict"
            elif (
                row["color"] == "unknown"
                and row["color_evidence"].get("predicted_state") == scene["color"]
            ):
                row["color"] = scene["color"]
                row["color_evidence"] = scene["color_evidence"]
                proof["color_source"] = "scene"
        lights = [
            row
            for row in observation["traffic_lights"]
            if not any(
                _iou(row["box"], new["box"]) >= self.minimum_agreement_iou
                for new in recovered
            )
        ] + recovered
        lights.sort(key=lambda row: (row["box"][0], row["box"][1]))
        audit.update(
            attempted=True,
            reason="corroborated_crop",
            crop_bounds=[left, top, right, bottom],
            crop_candidates=len(predictions),
            corroborated=len(mapped),
            recovered=[
                proof | {"color": row["color"], "color_evidence": row["color_evidence"]}
                for row in recovered
                for proof in evidence
                if proof["box"] == row["box"]
            ],
            elapsed_ns=perf_counter_ns() - started,
        )
        return observation | {"traffic_lights": lights}, audit
