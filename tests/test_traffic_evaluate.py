from src.traffic_evaluate import evaluate_lights


def label(box, state, *, direction="front", relevance="relevant"):
    x1, y1, x2, y2 = box
    return {
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "attributes": {"state": state, "direction": direction, "relevance": relevance},
    }


def test_duplicate_detections_cannot_inflate_color_or_detection_recall():
    labels = (label((0, 0, 10, 10), "red"),)
    predictions = [
        {"box": (0, 0, 10, 10), "color": "red"},
        {"box": (0, 0, 10, 10), "color": "green"},
    ]
    result = evaluate_lights(predictions, labels)["all"]
    assert result["matched"] == 1
    assert result["false_positives"] == 1
    assert result["detection_precision"] == 0.5
    assert result["detection_recall"] == 1
    assert result["matched_color_correct"] == 1


def test_unknown_does_not_count_as_correct_for_unknown_or_off_reference():
    labels = (
        label((0, 0, 10, 10), "unknown"),
        label((20, 0, 30, 10), "off"),
        label((40, 0, 50, 10), "off"),
    )
    predictions = [
        {"box": (0, 0, 10, 10), "color": "unknown"},
        {"box": (20, 0, 30, 10), "color": "unknown"},
        {"box": (40, 0, 50, 10), "color": "off"},
    ]
    result = evaluate_lights(predictions, labels)["all"]
    assert result["resolved_reference"] == result["matched_resolved_reference"] == 2
    assert result["matched_color_correct"] == 1
    assert result["matched_color_accuracy"] == 0.5
    assert result["correct_color_over_all_reference"] == 1 / 3
    assert result["color_coverage"] == 1 / 3
    assert result["color_abstentions"] == 2
    assert result["color_confusion"]["unknown"]["unknown"] == 1
    assert result["color_confusion"]["off"]["unknown"] == 1
