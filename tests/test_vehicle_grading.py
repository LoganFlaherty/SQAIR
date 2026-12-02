from src.journal_export import selected_structure
from src.journal_grounded_training import aligned_targets
from src.journal_grounding import objects_from_observation
from src.nearby_map import NearbySettings, build_nearby_map
from src.vehicle_grading import summarize_vehicle_checks, vehicle_check


def vehicle(box):
    return {"class_name": "car", "score": 0.9, "box": box}


def record(vehicles, facts):
    perception = {"vehicles": vehicles, "traffic_lights": []}
    return {
        "perception": perception,
        "selected_model": "small",
        "final_caption": "A saved journal.",
        "small": {
            "structured_output": {
                "objects": objects_from_observation(perception),
                "journal_facts": {"lights": [], "vehicles": facts},
            }
        },
    }


def test_vehicle_targets_use_the_existing_training_alignment():
    settings = NearbySettings(minimum_height_fraction=0.08)
    source = record(
        [vehicle([15, 40, 25, 55]), vehicle([5, 40, 25, 90])],
        [
            {"id": 1, "position": "left", "risk": "merge", "ahead_of": 0},
            {"id": 2, "position": "left", "risk": "none", "ahead_of": 1},
        ],
    )
    expected, _, _ = aligned_targets(
        {
            "input_size": [100, 100],
            "vehicle_annotations": build_nearby_map(
                source["perception"]["vehicles"], (100, 100), settings
            ),
            "traffic_light_annotations": [],
        },
        selected_structure(source)["objects"],
    )
    check = vehicle_check(source, [100, 100], settings)
    assert check["expected"] == expected["vehicles"]
    assert check["expected"][1]["ahead_of"] == 1
    assert check["status"] == "agrees"
    assert check["independent_reference_available"] is False


def test_withholding_and_late_outputs_preserve_target_denominators():
    source = record(
        [vehicle([44, 40, 56, 70])],
        [{"id": 1, "position": "front", "risk": "ram", "ahead_of": 0}],
    )
    checks = [
        vehicle_check(source | {"final_caption": None}, [100, 100], NearbySettings()),
        vehicle_check(source | {"deadline_missed": True}, [100, 100], NearbySettings()),
    ]
    summary = summarize_vehicle_checks(checks)
    assert summary["target_vehicles"] == 2
    assert summary["missing_vehicle_clauses"] == 2
    assert summary["vehicle_clause_coverage"] == 0
    assert summary["fields"]["position"]["published_agreement"] is None
    assert summary["fields"]["position"]["matching_over_all_targets"] == 0


def test_original_annotation_cutoff_does_not_renumber_remaining_targets():
    source = record(
        [vehicle([80, 72.3, 95, 80]), vehicle([44, 50, 56, 70])],
        [
            {"id": 1, "position": "right", "risk": "none", "ahead_of": 0},
            {"id": 2, "position": "front", "risk": "none", "ahead_of": 0},
        ],
    )
    check = vehicle_check(
        source, [100, 100], NearbySettings(minimum_height_fraction=0.08)
    )
    assert check["unscored_vehicle_ids"] == [1]
    assert [row["id"] for row in check["expected"]] == [2]
    assert check["status"] == "partly_scored"
    assert summarize_vehicle_checks([check])["target_vehicles"] == 1


def test_positive_relation_recall_does_not_reward_only_zero_relations():
    source = record(
        [vehicle([15, 40, 25, 55]), vehicle([5, 40, 25, 90])],
        [
            {"id": 1, "position": "left", "risk": "merge", "ahead_of": 0},
            {"id": 2, "position": "left", "risk": "none", "ahead_of": 0},
        ],
    )
    summary = summarize_vehicle_checks(
        [vehicle_check(source, [100, 100], NearbySettings())]
    )
    assert summary["fields"]["ahead_of"]["published_agreement"] == 0.5
    assert summary["relative_order"]["expected_relations"] == 1
    assert summary["relative_order"]["recall"] == 0
    assert summary["relative_order"]["precision"] is None


def test_grading_uses_the_published_large_model_instead_of_the_small_attempt():
    source = record(
        [vehicle([44, 40, 56, 70])],
        [{"id": 1, "position": "front", "risk": "ram", "ahead_of": 0}],
    )
    source["large"] = record(
        source["perception"]["vehicles"],
        [{"id": 1, "position": "left", "risk": "merge", "ahead_of": 0}],
    )["small"]
    source["selected_model"] = "large"
    check = vehicle_check(source, [100, 100], NearbySettings())
    assert check["status"] == "disagrees"
    assert check["comparisons"][0]["matches"]["position"] is False
    assert check["published"][0]["position"] == "left"
