"""Filter detector geometry without assigning traffic positions or risk labels."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GeometryFilter:
    minimum_height_fraction: float = 0.075
    minimum_area_fraction: float = 0.002
    border_margin_fraction: float = 0.002
    exclude_ego_vehicle: bool = True
    ego_minimum_width_fraction: float = 0.90
    ego_minimum_top_fraction: float = 0.35
    ego_minimum_bottom_fraction: float = 0.95

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name != "exclude_ego_vehicle" and (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(
                    "Object filter thresholds must be finite image fractions."
                )
        if (
            type(self.exclude_ego_vehicle) is not bool
            or not self.ego_minimum_top_fraction < self.ego_minimum_bottom_fraction
        ):
            raise ValueError("Object filter settings are invalid.")

    def apply(self, detections: list[dict], size: tuple[int, int]) -> list[dict]:
        width, height = size
        if any(type(value) is not int or value < 1 for value in size):
            raise ValueError("Object filtering requires positive image dimensions.")
        retained = []
        for row in detections:
            values = row["box"]
            if len(values) != 4 or any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in values
            ):
                raise ValueError("Object boxes require four finite coordinates.")
            left, top, right, bottom = [
                max(0.0, min(value / bound, 1.0))
                for value, bound in zip(
                    values, (width, height, width, height), strict=True
                )
            ]
            box_width, box_height = right - left, bottom - top
            if (
                box_width <= 0
                or box_height <= 0
                or box_height < self.minimum_height_fraction
                or box_width * box_height < self.minimum_area_fraction
            ):
                continue
            if (
                self.exclude_ego_vehicle
                and left <= self.border_margin_fraction
                and right >= 1 - self.border_margin_fraction
                and box_width >= self.ego_minimum_width_fraction
                and top >= self.ego_minimum_top_fraction
                and bottom >= self.ego_minimum_bottom_fraction
            ):
                continue
            retained.append(
                {
                    "class_name": row["class_name"],
                    "score": row["score"],
                    "box": [left * width, top * height, right * width, bottom * height],
                }
            )
        return retained
