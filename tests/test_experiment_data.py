from src.experiment_data import signal_check


def test_correct_signal_does_not_certify_an_unlabelled_vehicle_map():
    record = {
        "final_caption": "Red light. Vehicle in front.",
        "selected_model": "small",
        "small": {
            "structured_output": {
                "journal_facts": {
                    "lights": [{"id": 1, "color": "red"}],
                    "vehicles": [{"id": 1, "position": "front"}],
                },
                "objects": [
                    {"kind": "light", "id": 1, "box": [10, 10, 20, 30], "score": 0.9}
                ],
            }
        },
    }
    labels = [{"x": 10, "y": 10, "w": 10, "h": 20, "attributes": {"state": "red"}}]
    result = signal_check(record, labels, [100, 100])
    assert result["traffic_light_evaluation"]["all"]["matched_color_correct"] == 1
    assert result["whole_caption_correct"] is None
    assert result["vehicle_reference_available"] is False
