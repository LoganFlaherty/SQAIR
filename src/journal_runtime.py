"""Share perception, learned language generation and routing across input adapters."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from src.captioner import CaptionResult
from src.deadline_worker import DEADLINE_NS, validate_deadline_ns
from src.experiment import (
    ADAPTIVE,
    LARGE_ONLY,
    POLICIES,
    SMALL_ONLY,
    Decision,
    read_json,
)
from src.journal_data import TASK_ID
from src.quality import (
    QualityGate,
    SharpnessNormalization,
    measure_quality,
    quality_pixels,
)
from src.signal_recovery import SignalRecovery
from src.study_data import pixel_hash
from src.vehicle_geometry import GeometryFilter


def serialize_observation(
    observation: dict, size: tuple[int, int], *, candidate_limit: int = 12
) -> str:
    width, height = size
    parts = [
        "Journal traffic from detections. Boxes use image percentages, left top right bottom."
    ]
    for key, name in (("traffic_lights", "light"), ("vehicles", "vehicle")):
        rows = sorted(
            observation[key], key=lambda row: (-row["box"][3], -row["score"])
        )[:candidate_limit]
        for number, row in enumerate(rows, 1):
            box = " ".join(
                str(round(value * 100 / bound))
                for value, bound in zip(
                    row["box"], (width, height, width, height), strict=True
                )
            )
            label = (
                row.get("color", "unknown") if name == "light" else row["class_name"]
            )
            parts.append(
                f"{name} {number} {label} box {box} score {round(row['score'] * 100)}."
            )
    if len(parts) == 1:
        parts.append("No resolved detector candidates. Scene contents are unknown.")
    return " ".join(parts)


@dataclass(frozen=True)
class JournalRouting:
    small_token_threshold: float = 0.8
    large_budget_ns: int | None = None
    write_reserve_ns: int = 10_000_000
    score_source: str = "token_probability"
    small_fact_threshold: float = 0.85
    fallback_to_small: bool = False

    def __post_init__(self):
        if (
            type(self.small_token_threshold) not in (int, float)
            or not math.isfinite(self.small_token_threshold)
            or not 0 <= self.small_token_threshold <= 1
        ):
            raise ValueError("The routing score threshold must be a finite fraction.")
        if self.large_budget_ns is not None and (
            type(self.large_budget_ns) is not int or self.large_budget_ns <= 0
        ):
            raise ValueError(
                "The larger model budget must be a measured positive duration."
            )
        if type(self.write_reserve_ns) is not int or self.write_reserve_ns <= 0:
            raise ValueError("Journal writing requires a positive deadline reserve.")
        if self.score_source not in {"token_probability", "fact_confidence"}:
            raise ValueError("Choose a supported model routing score.")
        if (
            type(self.small_fact_threshold) not in (int, float)
            or not math.isfinite(self.small_fact_threshold)
            or not 0 <= self.small_fact_threshold <= 1
        ):
            raise ValueError("The factual routing threshold must be a finite fraction.")
        if type(self.fallback_to_small) is not bool:
            raise ValueError("The budget fallback setting must be a boolean.")


class JournalPipeline:
    def __init__(
        self,
        perception,
        small,
        large=None,
        *,
        routing=None,
        gate=None,
        normalization=None,
        geometry_filter=None,
        signal_recovery: SignalRecovery | None = None,
        quality_calibration=None,
        quality_size=None,
        deadline_ns=DEADLINE_NS,
        policy=ADAPTIVE,
    ):
        if policy not in POLICIES:
            raise ValueError("Choose a supported caption routing policy.")
        if policy == LARGE_ONLY and large is None:
            raise ValueError("The larger model policy requires a loaded larger model.")
        self.perception, self.small, self.large = perception, small, large
        self.routing = routing or JournalRouting()
        self.deadline_ns = validate_deadline_ns(deadline_ns)
        if self.routing.write_reserve_ns >= self.deadline_ns:
            raise ValueError(
                "The journal writing reserve must fit within the observation deadline."
            )
        self.gate = gate or QualityGate()
        self.normalization = normalization or SharpnessNormalization(0, 0)
        self.policy = policy
        self.geometry_filter = geometry_filter or GeometryFilter()
        self.signal_recovery = signal_recovery
        self.quality_calibration = quality_calibration
        if quality_size is not None and (
            len(quality_size) != 2
            or any(type(value) is not int or value < 3 for value in quality_size)
        ):
            raise ValueError("The image quality view requires positive pixel bounds.")
        self.quality_size = tuple(quality_size) if quality_size is not None else None

    def metadata(self) -> dict:
        return {
            "task_id": TASK_ID,
            "perception": self.perception.metadata(),
            "small": self.small.metadata(),
            "large": self.large.metadata() if self.large is not None else None,
            "routing": asdict(self.routing),
            "quality_gate": asdict(self.gate),
            "normalization": asdict(self.normalization),
            "policy": self.policy,
            "deadline_ns": self.deadline_ns,
            "geometry_filter": asdict(self.geometry_filter),
            "signal_recovery": (
                asdict(self.signal_recovery)
                if self.signal_recovery is not None
                else None
            ),
            "quality_size": self.quality_size,
            "operational_quality": self.policy == ADAPTIVE and self.gate.enabled,
            "quality_calibration": self.quality_calibration,
            "meaning": "Both input adapters use this pipeline. Language is generated by trained models. Geometry annotation targets are absent from inference. Routing uses the declared token or fact probability proxy. Candidate captions are not calibrated factual acceptance.",
        }

    def process(self, bgr: np.ndarray, *, started_ns: int) -> dict:
        deadline = started_ns + self.deadline_ns
        entered = perf_counter_ns()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        digest = pixel_hash(rgb)
        prepared = perf_counter_ns()
        quality = quality_view = None
        uses_quality = self.policy == ADAPTIVE and self.gate.enabled
        if uses_quality:
            quality_view = quality_pixels(rgb, self.quality_size)
            quality = measure_quality(quality_view)
        measured = perf_counter_ns() if uses_quality else prepared
        recovery_audit = None
        if self.signal_recovery is None:
            observation = self.perception.observe(rgb)
        else:
            observation, candidates = self.perception.observe_with_signal_candidates(
                rgb, minimum_score=self.signal_recovery.minimum_scene_score
            )
            observation, recovery_audit = self.signal_recovery.recover(
                self.perception,
                rgb,
                observation,
                candidates,
                deadline_ns=deadline - self.routing.write_reserve_ns,
            )
        perceived = perf_counter_ns()
        observation = {
            "vehicles": self.geometry_filter.apply(
                observation["vehicles"], (rgb.shape[1], rgb.shape[0])
            ),
            "traffic_lights": [
                {key: row[key] for key in ("class_name", "score", "box", "color")}
                for row in observation["traffic_lights"]
            ],
        }
        prompt = serialize_observation(observation, (rgb.shape[1], rgb.shape[0]))
        serialized = perf_counter_ns()
        small = large = None
        generation_deadline = deadline - self.routing.write_reserve_ns
        cached_features = feature_owner = None
        features_reused = False
        route_score = None

        def generate(model):
            nonlocal cached_features, feature_owner, features_reused
            if perf_counter_ns() >= generation_deadline:
                return CaptionResult(
                    error="The observation deadline leaves no generation time."
                )
            if (
                getattr(model, "feature_version", None) is not None
                and hasattr(model, "prepare_observation")
                and hasattr(model, "generate_prepared")
            ):
                model_started = perf_counter_ns()
                if cached_features is None:
                    cached_features = model.prepare_observation(rgb, observation)
                    feature_owner = model
                if (
                    model.image_encoder is feature_owner.image_encoder
                    and model.feature_version == feature_owner.feature_version
                    and model.memory_format == feature_owner.memory_format
                ):
                    features_reused = model is not feature_owner
                    return model.generate_prepared(
                        cached_features,
                        deadline_ns=generation_deadline,
                        started_ns=model_started,
                    )
            generate_observation = getattr(model, "generate_observation", None)
            if generate_observation is not None:
                return generate_observation(
                    rgb, observation, deadline_ns=generation_deadline
                )
            return model.generate(rgb, prompt, deadline_ns=generation_deadline)

        def selected(result, model, reasons):
            if result.insufficient_visual_evidence and result.valid:
                return Decision(
                    "abstained", None, model, (*reasons, "insufficient_visual_evidence")
                )
            if not result.valid or not (result.caption or "").strip():
                return Decision("failed", None, None, (*reasons, f"{model}_invalid"))
            return Decision("candidate", result.caption, model, reasons)

        if self.policy == LARGE_ONLY:
            large = generate(self.large)
            decision = selected(large, "large", ("fixed_large",))
        else:
            small = generate(self.small)
            gate_reasons = (
                self.gate.reasons(quality, self.normalization) if uses_quality else ()
            )
            factual_routing = self.routing.score_source == "fact_confidence"
            score = small.evidence_score if factual_routing else small.token_probability
            threshold = (
                self.routing.small_fact_threshold
                if factual_routing
                else self.routing.small_token_threshold
            )
            route_score = {
                "source": self.routing.score_source,
                "value": score,
                "threshold": threshold,
            }
            certain = (
                small.valid
                and not small.insufficient_visual_evidence
                and score is not None
                and math.isfinite(score)
                and 0 <= score <= 1
                and score >= threshold
            )
            if self.policy == SMALL_ONLY:
                decision = selected(small, "small", ("fixed_small",))
            elif gate_reasons:
                decision = Decision(
                    "abstained", None, None, ("severely_degraded", *gate_reasons)
                )
            elif certain:
                decision = selected(
                    small,
                    "small",
                    (
                        "small_fact_proxy_above_threshold"
                        if factual_routing
                        else "small_token_proxy_above_threshold",
                    ),
                )
            elif self.routing.large_budget_ns is None:
                decision = Decision(
                    "abstained", None, None, ("large_budget_unprofiled",)
                )
            elif self.large is None:
                decision = Decision("abstained", None, None, ("large_model_deferred",))
            elif (
                perf_counter_ns() + self.routing.large_budget_ns >= generation_deadline
            ):
                decision = (
                    selected(
                        small,
                        "small",
                        ("insufficient_escalation_budget", "small_fallback"),
                    )
                    if self.routing.fallback_to_small
                    else Decision(
                        "abstained", None, None, ("insufficient_escalation_budget",)
                    )
                )
            else:
                reason = "small_uncertain" if small.valid else "small_invalid"
                large = generate(self.large)
                if large.valid:
                    decision = selected(large, "large", (reason, "escalated"))
                else:
                    decision = selected(
                        small,
                        "small",
                        (reason, "escalated", "large_invalid", "small_fallback"),
                    )
        finished = perf_counter_ns()
        if finished >= deadline:
            decision = Decision("abstained", None, None, ("deadline_missed",))
        elif finished >= generation_deadline:
            decision = Decision(
                "abstained", None, None, ("generation_budget_exhausted",)
            )
        return {
            "pipeline_task_id": TASK_ID,
            "pipeline_deadline_ns": self.deadline_ns,
            "annotation_mode": "learned_journal",
            "small": asdict(small) if small is not None else None,
            "large": asdict(large) if large is not None else None,
            "quality": asdict(quality) if quality is not None else None,
            "quality_input_size": (
                [quality_view.shape[1], quality_view.shape[0]]
                if quality_view is not None
                else None
            ),
            "quality_measured": uses_quality,
            "input_pixel_hash": digest,
            "input_size": [rgb.shape[1], rgb.shape[0]],
            "perception": observation,
            "signal_recovery": recovery_audit,
            "routing_score": route_score,
            "shared_image_features": features_reused,
            "language_input": prompt,
            "decision": asdict(decision),
            "worker_timings_ns": {
                "decode_queue": entered - started_ns,
                "preprocess_hash": prepared - entered,
                "quality": measured - prepared,
                "perception": perceived - measured,
                "filter_serialize": serialized - perceived,
                "language_route": perf_counter_ns() - serialized,
            },
        }


def load_journal_pipeline(path: Path, *, policy: str | None = None) -> JournalPipeline:
    from src.journal_grounding import GroundedJournalModel
    from src.traffic import TrafficCaptioner

    profile = read_json(path)
    if profile.get("schema") != 1 or profile.get("task_id") != TASK_ID:
        raise ValueError("Use a learned journal pipeline profile.")
    if profile.get("small_backend") != "grounded":
        raise ValueError("The journal runtime requires a trained grounded model.")
    deadline_ns = validate_deadline_ns(profile.get("deadline_ns", DEADLINE_NS))
    gate = QualityGate(**profile.get("quality_gate", {}))
    quality_evidence = None
    if (
        gate.enabled
        and not profile.get("quality_reviewed", False)
        and profile.get("quality_gate_mode") != "experimental"
    ):
        raise ValueError(
            "An active image quality gate requires reviewed development calibration."
        )
    if gate.enabled or profile.get("quality_calibration") is not None:
        from src.journal_quality import validate_quality_calibration

        proof = validate_quality_calibration(profile)
        quality_evidence = {
            "artifact": profile["quality_calibration"],
            "status": proof["status"],
            "reason": proof["reason"],
            "review_count": proof["review_count"],
        }
    selected_policy = policy or profile.get("policy", ADAPTIVE)
    perception = TrafficCaptioner(
        detector_directory=Path(profile["detector_directory"]),
        color_directory=Path(profile["color_directory"]),
        memory_format=profile.get("detector_memory_format", "contiguous"),
    )
    extractor = getattr(perception.color_classifier, "extractor", None)
    small = GroundedJournalModel(
        Path(profile["small"]["directory"]),
        image_encoder=extractor.model if extractor else None,
        memory_format=profile.get("image_memory_format", "contiguous"),
        fact_guidance=profile["small"].get("fact_guidance", True),
        relative_order=profile["small"].get("relative_order", False),
    )
    load_large = selected_policy == LARGE_ONLY or (
        selected_policy != SMALL_ONLY
        and profile["routing"].get("large_budget_ns") is not None
    )
    large = None
    if load_large:
        if profile.get("large_backend") != "grounded":
            raise ValueError("Escalation requires a trained grounded expert.")
        large = GroundedJournalModel(
            Path(profile["large"]["directory"]),
            image_encoder=extractor.model if extractor else None,
            memory_format=profile.get("image_memory_format", "contiguous"),
            fact_guidance=profile["large"].get("fact_guidance", True),
            relative_order=profile["large"].get("relative_order", False),
        )
    return JournalPipeline(
        perception,
        small,
        large,
        routing=JournalRouting(**profile["routing"]),
        gate=gate,
        normalization=SharpnessNormalization(
            **profile.get("normalization", {"a": 0, "b": 0})
        ),
        policy=selected_policy,
        geometry_filter=GeometryFilter(**profile.get("geometry_filter", {})),
        signal_recovery=(
            SignalRecovery(**profile["signal_recovery"])
            if profile.get("signal_recovery") is not None
            else None
        ),
        quality_calibration=quality_evidence,
        quality_size=profile.get("quality_size"),
        deadline_ns=deadline_ns,
    )


def initialize_journal_worker(path: Path, policy: str | None = None) -> dict:
    global _pipeline
    _pipeline = load_journal_pipeline(path, policy=policy)
    _pipeline.perception.observe(np.zeros((1024, 2048, 3), dtype=np.uint8))
    if _pipeline.signal_recovery is not None:
        _pipeline.signal_recovery.warmup(
            _pipeline.perception, np.zeros((1024, 2048, 3), dtype=np.uint8)
        )
    for model in (_pipeline.small, _pipeline.large):
        if model is None:
            continue
        if hasattr(model, "generate_observation"):
            model.generate_observation(
                np.zeros((256, 512, 3), dtype=np.uint8),
                {
                    "traffic_lights": [],
                    "vehicles": [
                        {"class_name": "car", "score": 0.9, "box": [50, 100, 200, 220]}
                    ],
                },
                deadline_ns=perf_counter_ns() + 5_000_000_000,
            )
            continue
        model.generate(
            np.zeros((256, 512, 3), dtype=np.uint8),
            "Journal traffic. Vehicle car box 40 40 60 80.",
            deadline_ns=perf_counter_ns() + 5_000_000_000,
        )
    return _pipeline.metadata()


def journal_worker(payload: dict) -> dict:
    return _pipeline.process(payload["frame"], started_ns=payload["started_ns"])
