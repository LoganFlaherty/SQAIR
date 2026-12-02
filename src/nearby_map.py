"""Build nearby vehicle maps from explicit image geometry heuristics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

from src.experiment import read_json, write_json

TASK_ID = "traffic_lights_and_nearby_box_geometry_v1"


SOURCE = "box_geometry_heuristic"


GEOMETRY_VERSION = 2


MEANING = "Automatic image geometry estimates. Image regions approximate relative positions. Distant central boxes retain unknown alignment. Box size is not measured range. Omitted boxes are not certified safe. Risk flags are size proxies without measured motion or collision prediction. Vehicle numbers belong to one observation."


@dataclass(frozen=True)
class NearbySettings:
    minimum_height_fraction: float = 0.075
    minimum_area_fraction: float = 0.002
    risk_height_fraction: float = 0.20
    center_left_fraction: float = 0.40
    center_right_fraction: float = 0.60
    relative_bottom_margin: float = 0.04
    relative_height_ratio: float = 0.85
    minimum_horizontal_overlap: float = 0.25
    minimum_front_height_fraction: float = 0.12
    minimum_front_bottom_fraction: float = 0.52
    vanishing_point_y: float = 0.33
    perspective_alignment_fraction: float = 0.35
    border_margin_fraction: float = 0.002
    exclude_ego_vehicle: bool = True
    ego_minimum_width_fraction: float = 0.90
    ego_minimum_top_fraction: float = 0.35
    ego_minimum_bottom_fraction: float = 0.95

    def __post_init__(self):
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for name, value in asdict(self).items()
            if name != "exclude_ego_vehicle"
        ):
            raise ValueError("Nearby map settings must be finite numbers.")
        if type(self.exclude_ego_vehicle) is not bool:
            raise ValueError("The camera vehicle filter must be a boolean.")
        if (
            not 0 < self.minimum_height_fraction <= self.risk_height_fraction <= 1
            or not 0 <= self.minimum_area_fraction <= 1
            or not 0 < self.center_left_fraction < self.center_right_fraction < 1
            or not 0 <= self.relative_bottom_margin < 1
            or not 0 < self.relative_height_ratio < 1
            or not 0 < self.minimum_horizontal_overlap <= 1
            or not 0 < self.minimum_front_height_fraction <= 1
            or not 0 < self.minimum_front_bottom_fraction <= 1
            or not 0 <= self.vanishing_point_y < self.minimum_front_bottom_fraction
            or not 0 < self.perspective_alignment_fraction <= 1
            or not 0 <= self.border_margin_fraction < 0.1
            or not 0 < self.ego_minimum_width_fraction <= 1
            or not 0
            < self.ego_minimum_top_fraction
            < self.ego_minimum_bottom_fraction
            <= 1
        ):
            raise ValueError("Nearby map thresholds must be ordered image fractions.")


def _perspective_aligned(farther: dict, nearer: dict, settings: NearbySettings) -> bool:
    left, _, right, bottom = farther["normalized_box"]
    other_left, _, other_right, other_bottom = nearer["normalized_box"]
    if (
        bottom <= settings.vanishing_point_y
        or other_bottom <= settings.vanishing_point_y
    ):
        return False
    scale = (bottom - settings.vanishing_point_y) / (
        other_bottom - settings.vanishing_point_y
    )
    vanishing_x = (settings.center_left_fraction + settings.center_right_fraction) / 2
    projected_center = (
        vanishing_x + ((other_left + other_right) / 2 - vanishing_x) * scale
    )
    tolerance = settings.perspective_alignment_fraction * min(
        right - left, (other_right - other_left) * scale
    )
    return abs((left + right) / 2 - projected_center) <= tolerance


def build_nearby_map(
    detections: list[dict],
    size: tuple[int, int],
    settings: NearbySettings | None = None,
) -> dict:
    settings = settings or NearbySettings()
    width, height = size
    if any(type(value) is not int or value < 1 for value in size):
        raise ValueError("Nearby maps require positive image dimensions.")
    entries, omitted, omitted_ego = [], 0, 0
    for index, detection in enumerate(detections):
        values = detection["box"]
        if len(values) != 4 or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in values
        ):
            raise ValueError("Nearby vehicle boxes require four finite coordinates.")
        if values[2] <= values[0] or values[3] <= values[1]:
            raise ValueError("Nearby vehicle boxes must have positive area.")
        left, top, right, bottom = (
            max(0.0, min(value / bound, 1.0))
            for value, bound in zip(values, (width, height, width, height), strict=True)
        )
        box_height, box_width = bottom - top, right - left
        if (
            box_width <= 0
            or box_height <= 0
            or box_height < settings.minimum_height_fraction
            or box_width * box_height < settings.minimum_area_fraction
        ):
            omitted += 1
            continue
        if (
            settings.exclude_ego_vehicle
            and left <= settings.border_margin_fraction
            and right >= 1 - settings.border_margin_fraction
            and box_width >= settings.ego_minimum_width_fraction
            and top >= settings.ego_minimum_top_fraction
            and bottom >= settings.ego_minimum_bottom_fraction
        ):
            omitted_ego += 1
            continue
        center = (left + right) / 2
        region = (
            "left"
            if center < settings.center_left_fraction
            else "right"
            if center > settings.center_right_fraction
            else "center"
        )
        truncated = (
            min(left, top, 1 - right, 1 - bottom) <= settings.border_margin_fraction
        )
        depth_truncated = min(top, 1 - bottom) <= settings.border_margin_fraction
        front_confirmed = (
            region == "center"
            and box_height >= settings.minimum_front_height_fraction
            and bottom >= settings.minimum_front_bottom_fraction
        )
        size_flag = box_height >= settings.risk_height_fraction
        entries.append(
            {
                "source_index": index,
                "source_id": detection.get("source_id", str(index)),
                "detected_class": detection.get("class_name", "vehicle"),
                "normalized_box": [left, top, right, bottom],
                "height_fraction": box_height,
                "area_fraction": box_width * box_height,
                "image_region": region,
                "estimated_position": "directly_ahead"
                if front_confirmed
                else "unknown"
                if region == "center"
                else "adjacent_lane",
                "lane_label": "In front"
                if front_confirmed
                else "Alignment unclear"
                if region == "center"
                else f"{region.capitalize()} adjacent",
                "risk_size_threshold_met": size_flag,
                "risk_flag": "ram"
                if size_flag and front_confirmed
                else "proximity"
                if size_flag and region == "center"
                else "merge"
                if size_flag
                else None,
                "truncated": truncated,
                "depth_truncated": depth_truncated,
                "relative_ahead_of": None,
                "annotation_source": SOURCE,
                "human_reviewed": False,
            }
        )
    entries.sort(
        key=lambda row: (
            -row["normalized_box"][3],
            -row["height_fraction"],
            row["source_index"],
        )
    )
    for number, entry in enumerate(entries, 1):
        entry["vehicle_id"] = number
        if entry["depth_truncated"] or entry["estimated_position"] == "unknown":
            continue
        for nearer in reversed(entries[: number - 1]):
            if (
                nearer["image_region"] != entry["image_region"]
                or nearer["depth_truncated"]
                or nearer["estimated_position"] == "unknown"
            ):
                continue
            left, _, right, bottom = entry["normalized_box"]
            other_left, _, other_right, other_bottom = nearer["normalized_box"]
            overlap = max(0.0, min(right, other_right) - max(left, other_left)) / min(
                right - left, other_right - other_left
            )
            if (
                other_bottom - bottom >= settings.relative_bottom_margin
                and entry["height_fraction"]
                <= settings.relative_height_ratio * nearer["height_fraction"]
                and (
                    overlap >= settings.minimum_horizontal_overlap
                    or _perspective_aligned(entry, nearer, settings)
                )
            ):
                entry["relative_ahead_of"] = nearer["vehicle_id"]
                break
    result = {
        "entries": entries,
        "omitted_by_size": omitted,
        "omitted_ego_vehicle": omitted_ego,
        "geometry_version": GEOMETRY_VERSION,
        "settings": asdict(settings),
        "annotation_source": SOURCE,
        "meaning": MEANING,
    }
    result["text"] = format_nearby_map(result)
    return result


def format_nearby_map(result: dict) -> str:
    lines = ["Nearby Vehicle Map:"]
    for entry in result["entries"]:
        words = [entry["lane_label"]]
        if entry["risk_flag"] is not None:
            words.append(f"{entry['risk_flag']} risk")
        if entry["relative_ahead_of"] is not None:
            words.append(f"in front of vehicle {entry['relative_ahead_of']}")
        lines.append(f"{entry['vehicle_id']}. {'; '.join(words)}")
    if not result["entries"]:
        lines.append(
            "No detections remain after the display size and foreground filters."
        )
    return "\n".join(lines)


def save_nearby_profile(directory: Path, settings: NearbySettings) -> dict:
    detector = directory / "detector" / "selected_model"
    color = directory / "color_calibrated"
    payload = {
        "schema": 1,
        "task_id": TASK_ID,
        "geometry_version": GEOMETRY_VERSION,
        "settings": asdict(settings),
        "detector_directory": str(detector.resolve()) if detector.is_dir() else None,
        "color_directory": str(color.resolve()) if color.is_dir() else None,
        "annotation_source": SOURCE,
        "meaning": MEANING,
    }
    staging = directory / "nearby_map.next.json"
    write_json(staging, payload)
    staging.replace(directory / "nearby_map.json")
    return payload


def load_nearby_profile(path: Path) -> tuple[NearbySettings, dict]:
    payload = read_json(path)
    if (
        payload.get("schema") != 1
        or payload.get("task_id") != TASK_ID
        or payload.get("annotation_source") != SOURCE
    ):
        raise ValueError("Use a nearby geometry map profile.")
    return NearbySettings(**payload["settings"]), payload
