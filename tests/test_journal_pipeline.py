from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from src import journal_runtime, video
from src.captioner import CaptionResult
from src.experiment import (
    ADAPTIVE,
    LARGE_ONLY,
    SMALL_ONLY,
    UNCERTAINTY_ONLY,
)
from src.journal_data import TASK_ID
from src.journal_runtime import JournalPipeline, JournalRouting
from src.quality import QualityGate


class Perception:
    def observe(self, rgb):
        return {
            "traffic_lights": [
                {
                    "class_name": "traffic light",
                    "score": 0.9,
                    "box": [10, 10, 20, 20],
                    "color": "red",
                    "annotation": "PRIVATE LIGHT TARGET",
                }
            ],
            "vehicles": [
                {
                    "class_name": "car",
                    "score": 0.9,
                    "box": [40, 40, 60, 80],
                    "lane_label": "PRIVATE POSITION TARGET",
                    "risk_flag": "PRIVATE RISK TARGET",
                },
                {"class_name": "car", "score": 0.9, "box": [10, 40, 12, 43]},
                {"class_name": "car", "score": 0.9, "box": [0, 42, 100, 99]},
            ],
        }

    def metadata(self):
        return {"test_fixture": True}


class Model:
    def __init__(self, text, score):
        self.text, self.score = text, score
        self.calls = []

    def generate(self, rgb, geometry, *, deadline_ns):
        self.calls.append((rgb.copy(), geometry, deadline_ns))
        return CaptionResult(
            caption=self.text,
            token_probability=self.score,
            uncertainty_source="token_probability",
        )

    def metadata(self):
        return {"test_fixture": True}


def test_models_receive_the_same_image_and_filtered_geometry_without_annotation_targets():
    small = Model("The traffic relationship is unclear.", 0.2)
    large = Model("A car is across the median in the opposing flow.", 0.95)
    pipeline = JournalPipeline(
        Perception(), small, large, routing=JournalRouting(large_budget_ns=100_000_000)
    )
    image = np.full((100, 100, 3), (10, 20, 30), dtype=np.uint8)
    result = pipeline.process(image, started_ns=journal_runtime.perf_counter_ns())
    assert result["decision"]["selected_model"] == "large"
    assert result["decision"]["final_caption"] == large.text
    assert "escalated" in result["decision"]["route_reasons"]
    first, second = small.calls[0], large.calls[0]
    assert np.array_equal(first[0], second[0])
    assert tuple(first[0][0, 0]) == (30, 20, 10)
    assert first[1] == second[1]
    assert "PRIVATE" not in first[1]
    assert "vehicle 1 car box 40 40 60 80" in first[1]
    assert "vehicle 2" not in first[1]
    assert "light 1 red" in first[1]
    assert result["decision"]["status"] == "candidate"
    assert set(result["perception"]["vehicles"][0]) == {"class_name", "box", "score"}


def test_fact_confidence_drives_escalation_and_reuses_original_image_features():
    encoder = object()

    class GroundedModel:
        feature_version = "test_shared_features"
        image_encoder = encoder
        memory_format = "contiguous"

        def __init__(self, score):
            self.score = score
            self.preparations = []
            self.generations = []

        def prepare_observation(self, rgb, observation):
            self.preparations.append((rgb, observation))
            return object()

        def generate_prepared(self, prepared, *, deadline_ns, started_ns):
            self.generations.append(prepared)
            return CaptionResult(
                caption="Learned traffic journal.",
                token_probability=1.0,
                evidence_score=self.score,
            )

    small, large = GroundedModel(0.4), GroundedModel(0.95)
    result = JournalPipeline(
        Perception(),
        small,
        large,
        routing=JournalRouting(
            score_source="fact_confidence", large_budget_ns=100_000_000
        ),
    ).process(
        np.zeros((100, 100, 3), dtype=np.uint8),
        started_ns=journal_runtime.perf_counter_ns(),
    )
    assert result["decision"]["selected_model"] == "large"
    assert result["shared_image_features"]
    assert result["routing_score"] == {
        "source": "fact_confidence",
        "value": 0.4,
        "threshold": 0.85,
    }
    assert len(small.preparations) == 1 and not large.preparations
    assert small.generations[0] is large.generations[0]
    assert all(
        set(row) == {"class_name", "score", "box"}
        for row in small.preparations[0][1]["vehicles"]
    )


def test_budget_fallback_preserves_the_small_candidate_and_skips_large(monkeypatch):
    now = 950_000_000
    monkeypatch.setattr(journal_runtime, "perf_counter_ns", lambda: now)
    small, large = Model("Uncertain candidate.", 0.2), Model("Larger candidate.", 0.99)
    result = JournalPipeline(
        Perception(),
        small,
        large,
        routing=JournalRouting(large_budget_ns=100_000_000, fallback_to_small=True),
    ).process(np.zeros((100, 100, 3), dtype=np.uint8), started_ns=0)
    assert result["decision"]["selected_model"] == "small"
    assert result["decision"]["status"] == "candidate" and not large.calls
    assert "insufficient_escalation_budget" in result["decision"]["route_reasons"]


@pytest.mark.parametrize("policy", [None, SMALL_ONLY, LARGE_ONLY])
def test_fixed_and_confident_routes_do_not_add_hidden_language_calls(policy):
    small, large = (
        Model("A nearby car is visible.", 0.95),
        Model("Another journal.", 0.95),
    )
    arguments = {"policy": policy} if policy else {}
    pipeline = JournalPipeline(Perception(), small, large, **arguments)
    result = pipeline.process(
        np.zeros((100, 100, 3), dtype=np.uint8),
        started_ns=journal_runtime.perf_counter_ns(),
    )
    assert result["decision"]["status"] == "candidate"
    assert (len(small.calls), len(large.calls)) == (
        (0, 1) if policy == LARGE_ONLY else (1, 0)
    )


def test_quality_gate_screens_escalation_separately_from_model_probability():
    small, large = Model("A car.", 0.99), Model("A car.", 0.99)
    pipeline = JournalPipeline(
        Perception(),
        small,
        large,
        gate=QualityGate(dark_threshold=0.5),
        routing=JournalRouting(large_budget_ns=1),
    )
    result = pipeline.process(
        np.zeros((100, 100, 3), dtype=np.uint8),
        started_ns=journal_runtime.perf_counter_ns(),
    )
    assert result["decision"]["status"] == "abstained"
    assert "severely_degraded" in result["decision"]["route_reasons"]
    assert small.calls and not large.calls


@pytest.mark.parametrize("policy", [SMALL_ONLY, LARGE_ONLY, UNCERTAINTY_ONLY, ADAPTIVE])
def test_policies_without_an_operational_gate_skip_all_quality_work(
    monkeypatch, policy
):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "Quality resizing or feature extraction ran outside the quality policy."
        )

    monkeypatch.setattr(journal_runtime, "quality_pixels", forbidden)
    monkeypatch.setattr(journal_runtime, "measure_quality", forbidden)
    gate = QualityGate() if policy == ADAPTIVE else QualityGate(dark_threshold=0.5)
    small, large = Model("Small journal.", 0.2), Model("Large journal.", 0.9)
    pipeline = JournalPipeline(
        Perception(),
        small,
        large,
        policy=policy,
        gate=gate,
        quality_size=(512, 256),
        routing=JournalRouting(large_budget_ns=100_000_000),
    )
    result = pipeline.process(
        np.zeros((100, 100, 3), np.uint8), started_ns=journal_runtime.perf_counter_ns()
    )
    assert result["quality"] is None and result["quality_input_size"] is None
    assert (
        result["quality_measured"] is False
        and result["worker_timings_ns"]["quality"] == 0
    )
    assert pipeline.metadata()["operational_quality"] is False
    assert result["decision"]["selected_model"] == (
        "small" if policy == SMALL_ONLY else "large"
    )


@pytest.mark.parametrize(
    "written_ns, publishes", [(950_000_000, True), (1_000_000_001, False)]
)
def test_publication_enforces_one_second_including_writing(
    monkeypatch, written_ns, publishes
):
    times = iter((900_000_000, 910_000_000, written_ns))
    monkeypatch.setattr(video, "perf_counter_ns", lambda: next(times))
    response = SimpleNamespace(
        status="completed",
        request_id=1,
        value={
            "pipeline_task_id": TASK_ID,
            "pipeline_deadline_ns": 1_000_000_000,
            "small": None,
            "decision": {
                "status": "candidate",
                "final_caption": "A nearby vehicle is visible.",
                "selected_model": "small",
                "route_reasons": ("fixed_small",),
            },
        },
    )
    record = video._finish_observation(
        {
            "started_ns": 0,
            "annotation_mode": "learned_journal",
            "deadline_ns": 1_000_000_000,
        },
        response,
        StringIO(),
    )
    assert (record["status"] == "candidate") is publishes
    assert record["deadline_ns"] == 1_000_000_000
    assert record["deadline_missed"] is not publishes


def test_worker_and_publication_cannot_silently_use_different_deadlines(monkeypatch):
    monkeypatch.setattr(video, "perf_counter_ns", lambda: 1)
    response = SimpleNamespace(
        status="completed",
        request_id=1,
        value={
            "pipeline_task_id": TASK_ID,
            "pipeline_deadline_ns": 1_000_000_000,
            "small": None,
        },
    )
    with pytest.raises(ValueError, match="deadlines must match"):
        video._finish_observation(
            {
                "started_ns": 0,
                "annotation_mode": "learned_journal",
                "deadline_ns": 1_200_000_000,
            },
            response,
            StringIO(),
        )
