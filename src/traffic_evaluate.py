"""Evaluate detected signal colors against reference labels after inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real

COLORS = ("red", "yellow", "green", "red_yellow", "off", "unknown")
Box = tuple[float, float, float, float]


def sanitize_reference_signals(
    labels, size: tuple[int, int]
) -> tuple[tuple[dict, ...], int]:
    width, height = size
    references = []
    for label in labels:
        try:
            x, y, box_width, box_height = (
                _number(label[key]) for key in ("x", "y", "w", "h")
            )
        except (KeyError, TypeError, ValueError):
            continue
        if box_width <= 0 or box_height <= 0:
            continue
        left, top = max(0.0, x), max(0.0, y)
        right, bottom = (
            min(float(width), x + box_width),
            min(float(height), y + box_height),
        )
        if right > left and bottom > top:
            references.append(
                {**label, "x": left, "y": top, "w": right - left, "h": bottom - top}
            )
    return tuple(references), len(labels) - len(references)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Signal coordinates and scores must be finite numbers.")
    return float(value)


def _box(values: Sequence[object]) -> Box:
    if not isinstance(values, Sequence) or len(values) != 4:
        raise ValueError("A signal box must contain four coordinates.")
    x1, y1, x2, y2 = (_number(value) for value in values)
    area = (x2 - x1) * (y2 - y1)
    if x2 <= x1 or y2 <= y1 or not isfinite(area) or area <= 0:
        raise ValueError(
            "A signal box must have finite positive width, height and area."
        )
    return x1, y1, x2, y2


def _color(value: object) -> str:
    if value not in COLORS:
        raise ValueError(f"Signal color must be one of {COLORS}.")
    return value


def _iou(first: Box, second: Box) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    if intersection == 0:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    scale = max(first_area, second_area)
    return (intersection / scale) / (
        first_area / scale + second_area / scale - intersection / scale
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _summary(
    predicted: list[dict],
    references: list[dict],
    matches: list[tuple[int, int]],
    reference_ids: set[int],
    *,
    include_precision: bool,
) -> dict:
    selected = [
        (prediction, reference)
        for prediction, reference in matches
        if reference in reference_ids
    ]
    confusion = {actual: dict.fromkeys(COLORS, 0) for actual in COLORS}
    resolved = sum(references[index]["color"] != "unknown" for index in reference_ids)
    reported = 0
    correct = 0
    matched_resolved = 0
    for prediction, reference in selected:
        actual = references[reference]["color"]
        emitted = predicted[prediction]["color"]
        confusion[actual][emitted] += 1
        reported += emitted != "unknown"
        matched_resolved += actual != "unknown"
        correct += actual != "unknown" and actual == emitted
    count = len(reference_ids)
    summary = {
        "reference": count,
        "matched": len(selected),
        "misses": count - len(selected),
        "detection_recall": _ratio(len(selected), count),
        "resolved_reference": resolved,
        "unresolved_reference": count - resolved,
        "matched_resolved_reference": matched_resolved,
        "matched_color_correct": correct,
        "reported_color_count": reported,
        "color_abstentions": len(selected) - reported,
        "color_coverage": _ratio(reported, len(selected)),
        "color_coverage_over_all_reference": _ratio(reported, count),
        "matched_color_accuracy": _ratio(correct, matched_resolved),
        "correct_color_over_all_reference": _ratio(correct, count),
        "correct_color_over_resolved_reference": _ratio(correct, resolved),
        "color_confusion": confusion,
    }
    if include_precision:
        summary.update(
            detected=len(predicted),
            false_positives=len(predicted) - len(selected),
            detection_precision=_ratio(len(selected), len(predicted)),
        )
    return summary


def evaluate_lights(
    predicted: list[dict], labels: tuple[dict, ...], *, iou_threshold: float = 0.3
) -> dict:
    """Match original pixel boxes once, then measure detection and resolved color.

    Unknown references remain in detection and coverage denominators. They are
    excluded from resolved color accuracy, and an unknown prediction never counts
    as a correct color. Off is correct only when explicitly predicted as off.
    The relevant front subset reuses global matches. Precision is undefined for
    that subset because the predictions do not classify signal relevance.
    """
    iou_threshold = _number(iou_threshold)
    if not 0 < iou_threshold <= 1:
        raise ValueError(
            "The signal matching threshold must exceed zero and be at most one."
        )
    predictions = []
    for item in predicted:
        if not isinstance(item, Mapping) or "box" not in item:
            raise ValueError("Each signal prediction must contain a box and color.")
        if "score" in item and not 0 <= _number(item["score"]) <= 1:
            raise ValueError("A signal score must be within zero and one.")
        predictions.append(
            {"box": _box(item["box"]), "color": _color(item.get("color", "unknown"))}
        )
    references = []
    for item in labels:
        if not isinstance(item, Mapping) or any(
            key not in item for key in ("x", "y", "w", "h")
        ):
            raise ValueError("Each reference signal must contain x, y, w and h.")
        attributes = item.get("attributes", {})
        if not isinstance(attributes, Mapping):
            raise TypeError("Reference signal attributes must be an object.")
        x, y, width, height = (_number(item[key]) for key in ("x", "y", "w", "h"))
        references.append(
            {
                "box": _box((x, y, x + width, y + height)),
                "color": _color(attributes.get("state", "unknown")),
                "relevant_front": attributes.get("direction") == "front"
                and attributes.get("relevance") == "relevant",
            }
        )
    candidates = []
    for prediction, emitted in enumerate(predictions):
        for reference, actual in enumerate(references):
            overlap = _iou(emitted["box"], actual["box"])
            if overlap >= iou_threshold:
                candidates.append((overlap, prediction, reference))
    used_predictions, used_references = set(), set()
    matches = []
    for _, prediction, reference in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        if prediction not in used_predictions and reference not in used_references:
            matches.append((prediction, reference))
            used_predictions.add(prediction)
            used_references.add(reference)
    relevant = {
        index for index, item in enumerate(references) if item["relevant_front"]
    }
    return {
        "iou_threshold": iou_threshold,
        "all": _summary(
            predictions,
            references,
            matches,
            set(range(len(references))),
            include_precision=True,
        ),
        "relevant_front": _summary(
            predictions, references, matches, relevant, include_precision=False
        ),
        "pairs": [
            {
                "prediction_index": prediction,
                "reference_index": reference,
                "predicted_color": predictions[prediction]["color"],
                "reference_color": references[reference]["color"],
                "iou": _iou(
                    predictions[prediction]["box"], references[reference]["box"]
                ),
            }
            for prediction, reference in matches
        ],
        "matching": "Greedy descending IoU, with each prediction and reference used once. Relevant front metrics reuse the global matches. Unmatched prediction relevance is unknown, so subset precision and false positives are not estimated.",
    }
