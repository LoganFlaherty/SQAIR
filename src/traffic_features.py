"""Estimate visible lamp color and apparent vehicle size with explicit heuristics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class LightColorThresholds:
    minimum_width: int = 5
    minimum_height: int = 9
    minimum_crop_pixels: int = 80
    minimum_saturation: int = 40
    minimum_value: int = 80
    minimum_component_pixels: int = 6
    minimum_component_span: int = 2
    minimum_color_fraction: float = 0.003
    red_hue_max: int = 10
    red_hue_min: int = 170
    yellow_hue_min: int = 18
    yellow_hue_max: int = 38
    green_hue_min: int = 40
    green_hue_max: int = 95
    maximum_red_yellow_center_offset: float = 0.35

    def __post_init__(self) -> None:
        for value in (
            self.minimum_width,
            self.minimum_height,
            self.minimum_crop_pixels,
            self.minimum_component_pixels,
            self.minimum_component_span,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Color resolution thresholds must be positive integers."
                )
        for value in (self.minimum_saturation, self.minimum_value):
            if type(value) is not int or not 0 <= value <= 255:
                raise ValueError("Saturation and value thresholds must be bytes.")
        if not (
            0
            <= self.red_hue_max
            < self.yellow_hue_min
            <= self.yellow_hue_max
            < self.green_hue_min
            <= self.green_hue_max
            < self.red_hue_min
            <= 179
        ):
            raise ValueError(
                "Hue ranges must be ordered and disjoint within OpenCV hue bounds."
            )
        for value in (
            self.minimum_color_fraction,
            self.maximum_red_yellow_center_offset,
        ):
            if not 0 < value <= 1:
                raise ValueError(
                    "Color fraction and center offset must be positive fractions."
                )


@dataclass(frozen=True)
class LightColorEstimate:
    color: str
    crop_size: tuple[int, int]
    pixel_counts: dict[str, int]
    pixel_fractions: dict[str, float]
    component_counts: dict[str, int]
    largest_components: dict[str, int]
    reason: str
    thresholds: dict


def estimate_light_color(
    rgb: np.ndarray, *, thresholds: LightColorThresholds | None = None
) -> LightColorEstimate:
    """Measure resolved bright color components without inferring an unlit lamp state."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 1
    ):
        raise ValueError("Lamp color requires a nonempty uint8 RGB crop.")
    thresholds = thresholds or LightColorThresholds()
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    bright = (saturation >= thresholds.minimum_saturation) & (
        value >= thresholds.minimum_value
    )
    masks = {
        "red": bright
        & ((hue <= thresholds.red_hue_max) | (hue >= thresholds.red_hue_min)),
        "yellow": bright
        & (hue >= thresholds.yellow_hue_min)
        & (hue <= thresholds.yellow_hue_max),
        "green": bright
        & (hue >= thresholds.green_hue_min)
        & (hue <= thresholds.green_hue_max),
    }
    counts = {color: int(mask.sum()) for color, mask in masks.items()}
    fractions = {color: count / (height * width) for color, count in counts.items()}
    component_counts = {}
    largest_components = {}
    centers = {}
    for color, mask in masks.items():
        _, _, statistics, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        resolved = [
            index
            for index, row in enumerate(statistics[1:], start=1)
            if row[cv2.CC_STAT_AREA] >= thresholds.minimum_component_pixels
            and row[cv2.CC_STAT_WIDTH] >= thresholds.minimum_component_span
            and row[cv2.CC_STAT_HEIGHT] >= thresholds.minimum_component_span
        ]
        component_counts[color] = len(resolved)
        largest = max(
            resolved,
            key=lambda index: statistics[index, cv2.CC_STAT_AREA],
            default=None,
        )
        largest_components[color] = (
            int(statistics[largest, cv2.CC_STAT_AREA]) if largest is not None else 0
        )
        centers[color] = centroids[largest] if largest is not None else None
    color = "unknown"
    if (
        width < thresholds.minimum_width
        or height < thresholds.minimum_height
        or height * width < thresholds.minimum_crop_pixels
    ):
        reason = "The crop is too small to resolve lamp color reliably."
    else:
        resolved_colors = [
            name
            for name in masks
            if component_counts[name]
            and fractions[name] >= thresholds.minimum_color_fraction
        ]
        if len(resolved_colors) == 1:
            color = resolved_colors[0]
            reason = "One resolved bright saturated color passes the provisional rules."
        elif set(resolved_colors) == {"red", "yellow"}:
            red_center, yellow_center = centers["red"], centers["yellow"]
            if (
                component_counts["red"] == component_counts["yellow"] == 1
                and red_center[1] < yellow_center[1]
                and abs(red_center[0] - yellow_center[0]) / width
                <= thresholds.maximum_red_yellow_center_offset
            ):
                color = "red_yellow"
                reason = (
                    "Resolved red above yellow passes the provisional layout rules."
                )
            else:
                reason = "Multiple colors do not resolve to an unambiguous lamp layout."
        elif resolved_colors:
            reason = "Conflicting resolved colors require abstention."
        else:
            reason = "No resolved bright saturated lamp component passes the provisional rules."
    return LightColorEstimate(
        color=color,
        crop_size=(width, height),
        pixel_counts=counts,
        pixel_fractions=fractions,
        component_counts=component_counts,
        largest_components=largest_components,
        reason=reason,
        thresholds=asdict(thresholds),
    )


@dataclass(frozen=True)
class VehicleProximityEstimate:
    category: str
    image_side: str
    height_fraction: float
    truncated: bool


def estimate_vehicle_proximity(
    box: tuple[float, float, float, float],
    *,
    close_height_fraction: float = 0.25,
    medium_height_fraction: float = 0.10,
) -> VehicleProximityEstimate:
    """Describe apparent vehicle size without estimating physical distance or lane."""
    if len(box) != 4 or any(
        isinstance(value, bool) or not isfinite(value) for value in box
    ):
        raise ValueError("A vehicle box requires four finite normalized coordinates.")
    left, top, right, bottom = box
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise ValueError(
            "Vehicle coordinates must form a positive box within zero and one."
        )
    if not 0 < medium_height_fraction < close_height_fraction <= 1:
        raise ValueError(
            "Apparent proximity thresholds must be ordered positive fractions."
        )
    center = (left + right) / 2
    side = "left" if center < 1 / 3 else "right" if center > 2 / 3 else "center"
    height = bottom - top
    truncated = min(left, top, 1 - right, 1 - bottom) <= 1e-6
    category = (
        "unknown"
        if truncated
        else "visually_close"
        if height >= close_height_fraction
        else "medium"
        if height >= medium_height_fraction
        else "far"
    )
    return VehicleProximityEstimate(category, side, height, truncated)
