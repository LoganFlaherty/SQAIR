from itertools import pairwise

from src.experiment import POLICIES
from src.policy_comparison import (
    policy_orders,
    published_lights,
    summarize_policy,
)


def test_policy_order_balances_positions_and_immediate_predecessors():
    orders = policy_orders()
    assert len(orders) == 4
    for position in range(4):
        assert {order[position] for order in orders} == set(POLICIES)
    pairs = [(left, right) for order in orders for left, right in pairwise(order)]
    assert len(pairs) == len(set(pairs)) == 12


def records():
    structured = {
        "journal_facts": {"lights": [{"id": 1, "color": "green"}], "vehicles": []},
        "objects": [{"kind": "light", "id": 1, "score": 0.9, "box": [10, 10, 20, 30]}],
    }
    return [
        {
            "observation_id": "first",
            "input_size": [100, 100],
            "status": "candidate",
            "final_caption": "Green light.",
            "selected_model": "large",
            "large": {"structured_output": structured},
            "deadline_missed": False,
            "route_reasons": ["escalated"],
            "timings_ns": {"total": 800_000_000},
        },
        {
            "observation_id": "second",
            "input_size": [100, 100],
            "status": "abstained",
            "final_caption": None,
            "selected_model": None,
            "small": {"structured_output": structured},
            "deadline_missed": False,
            "route_reasons": ["severely_degraded"],
            "timings_ns": {"total": 500_000_000},
        },
    ]


def test_withheld_signals_remain_in_reference_recall_denominators():
    reference = {"x": 10, "y": 10, "w": 10, "h": 20, "attributes": {"state": "green"}}
    additional = {"x": 50, "y": 10, "w": 10, "h": 20, "attributes": {"state": "red"}}
    summary = summarize_policy(
        records(), {"first": [reference, additional], "second": [reference]}
    )
    assert summary["candidate_coverage"] == 0.5
    assert summary["large_calls"] == summary["quality_abstentions"] == 1
    assert summary["traffic_lights"]["correct_colors"] == 1
    assert summary["traffic_lights"]["resolved_reference_lights"] == 3
    assert summary["traffic_lights"]["reported_color_precision"] == 1
    assert summary["traffic_lights"]["correct_color_recall"] == 1 / 3
    assert published_lights(records()[1]) == []
