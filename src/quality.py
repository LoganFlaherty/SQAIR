from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from itertools import product
from math import isfinite, log1p

import cv2
import numpy as np
from PIL import Image

QUALITY_VIEW_VERSION = "rgb_bicubic_thumbnail_laplacian_v1"


def quality_pixels(rgb: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    """Create the declared quality view without modifying model input pixels."""
    if size is None:
        return rgb
    if len(size) != 2 or any(type(value) is not int or value < 3 for value in size):
        raise ValueError("The quality view requires valid pixel dimensions.")
    image = Image.fromarray(rgb)
    image.thumbnail(size, Image.Resampling.BICUBIC, reducing_gap=None)
    return np.asarray(image)


@dataclass(frozen=True, slots=True)
class QualityFeatures:
    laplacian_variance: float
    mean_intensity: float
    dark_fraction: float
    bright_fraction: float
    contrast_p90: float

    def __post_init__(self) -> None:
        variance = self.laplacian_variance
        if not isfinite(variance) or variance < 0:
            raise ValueError("Laplacian variance must be finite and nonnegative.")
        for feature in fields(self)[1:]:
            value = getattr(self, feature.name)
            if not 0 <= value <= 1:
                raise ValueError(f"{feature.name} must be within zero and one.")


def measure_quality(rgb: np.ndarray) -> QualityFeatures:
    """Measure signal statistics on the RGB pixels sent to the models."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 3
    ):
        raise ValueError("Quality requires a uint8 RGB image at least 3 by 3 pixels.")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_float = gray.astype(np.float64)
    luminance = gray_float / 255
    laplacian = cv2.Laplacian(
        gray_float, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101
    )
    p05, p95 = np.percentile(gray, (5, 95), method="linear")
    return QualityFeatures(
        laplacian_variance=float(laplacian[1:-1, 1:-1].var(ddof=0)),
        mean_intensity=float(luminance.mean()),
        dark_fraction=float(np.mean(gray <= 12)),
        bright_fraction=float(np.mean(gray >= 243)),
        contrast_p90=float((p95 - p05) / 255),
    )


@dataclass(frozen=True, slots=True)
class SharpnessNormalization:
    a: float
    b: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value >= 0 for value in (self.a, self.b)):
            raise ValueError("Sharpness anchors must be finite and nonnegative.")

    @classmethod
    def fit(cls, features: Sequence[QualityFeatures]) -> SharpnessNormalization:
        if not features:
            raise ValueError("Sharpness normalization requires development features.")
        log_variances = [log1p(item.laplacian_variance) for item in features]
        a, b = np.percentile(log_variances, (5, 95), method="linear")
        return cls(float(a), float(b))

    def scale(self, raw_variance: float) -> float | None:
        if not isfinite(raw_variance) or raw_variance < 0:
            raise ValueError("Laplacian variance must be finite and nonnegative.")
        if self.b <= self.a:
            return None
        scaled = (log1p(raw_variance) - self.a) / (self.b - self.a)
        return min(1.0, max(0.0, scaled))


@dataclass(frozen=True, slots=True)
class QualityGate:
    dark_threshold: float | None = None
    bright_threshold: float | None = None
    sharpness_threshold: float | None = None
    contrast_threshold: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            threshold = getattr(self, field.name)
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError(f"{field.name} must be within zero and one.")
        if (self.sharpness_threshold is None) != (self.contrast_threshold is None):
            raise ValueError("Set both sharpness and contrast thresholds together.")

    @property
    def enabled(self) -> bool:
        return any(
            threshold is not None
            for threshold in (
                self.dark_threshold,
                self.bright_threshold,
                self.sharpness_threshold,
            )
        )

    def reasons(
        self, features: QualityFeatures, normalization: SharpnessNormalization
    ) -> tuple[str, ...]:
        reasons = []
        if (
            self.dark_threshold is not None
            and features.dark_fraction > self.dark_threshold
        ):
            reasons.append("excess_dark_pixels")
        if (
            self.bright_threshold is not None
            and features.bright_fraction > self.bright_threshold
        ):
            reasons.append("excess_bright_pixels")
        if (
            self.sharpness_threshold is not None
            and self.contrast_threshold is not None
            and features.contrast_p90 < self.contrast_threshold
        ):
            sharpness = normalization.scale(features.laplacian_variance)
            if sharpness is not None and sharpness < self.sharpness_threshold:
                reasons.append("low_sharpness_and_contrast")
        return tuple(reasons)


@dataclass(frozen=True, slots=True)
class BinThresholds:
    lower: float
    upper: float

    def category(self, value: float) -> str:
        if value < self.lower:
            return "low"
        if value > self.upper:
            return "high"
        return "middle"


@dataclass(frozen=True, slots=True)
class QualityBins:
    thresholds: dict[str, BinThresholds]

    @classmethod
    def fit(cls, features: Sequence[QualityFeatures]) -> QualityBins:
        if not features:
            raise ValueError("Quality bins require development features.")
        thresholds = {}
        for field in fields(QualityFeatures):
            values = [getattr(item, field.name) for item in features]
            lower, upper = np.percentile(values, (100 / 3, 200 / 3), method="linear")
            thresholds[field.name] = BinThresholds(float(lower), float(upper))
        return cls(thresholds)

    def categories(self, quality: QualityFeatures) -> dict[str, str]:
        return {
            name: thresholds.category(getattr(quality, name))
            for name, thresholds in self.thresholds.items()
        }


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    quality: QualityFeatures
    evidence_usable: bool | None
    useful_caption: bool
    unsupported_caption: bool
    escalated: bool
    large_ns: int
    quality_ns: int
    small_ns: int = 0

    def __post_init__(self) -> None:
        if min(self.large_ns, self.quality_ns, self.small_ns) < 0:
            raise ValueError("Calibration timings must be nonnegative.")


@dataclass(frozen=True, slots=True)
class GateOutcome:
    gate: QualityGate
    estimated_latency_ns: int
    useful_captions: int
    unsupported_captions: int
    escalations: int
    suppressed_frames: int
    suppressed_usable_images: int | None
    useful_caption_loss: float
    estimated_latency_savings_ns: int

    @classmethod
    def from_dict(cls, payload: dict) -> GateOutcome:
        return cls(**(payload | {"gate": QualityGate(**payload["gate"])}))


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    normalization: SharpnessNormalization
    gate: QualityGate
    bins: QualityBins
    candidate_count: int
    candidates: tuple[GateOutcome, ...]
    baseline: GateOutcome
    selected: GateOutcome
    reason: str
    sample_count: int
    uses_human_image_usability: bool = True

    @classmethod
    def from_dict(cls, payload: dict) -> CalibrationResult:
        return cls(
            normalization=SharpnessNormalization(**payload["normalization"]),
            gate=QualityGate(**payload["gate"]),
            bins=QualityBins(
                {
                    name: BinThresholds(**values)
                    for name, values in payload["bins"]["thresholds"].items()
                }
            ),
            candidate_count=payload["candidate_count"],
            candidates=tuple(
                GateOutcome.from_dict(item) for item in payload["candidates"]
            ),
            baseline=GateOutcome.from_dict(payload["baseline"]),
            selected=GateOutcome.from_dict(payload["selected"]),
            reason=payload["reason"],
            sample_count=payload["sample_count"],
            uses_human_image_usability=payload.get("uses_human_image_usability", True),
        )


def _percentiles(
    values: Sequence[float], percentiles: Sequence[int]
) -> tuple[float, ...]:
    return tuple(
        float(value) for value in np.percentile(values, percentiles, method="linear")
    )


def candidate_gates(
    features: Sequence[QualityFeatures], normalization: SharpnessNormalization
) -> tuple[QualityGate, ...]:
    if not features:
        raise ValueError("Gate candidates require development features.")
    dark_values = _percentiles([item.dark_fraction for item in features], (99, 95))
    bright_values = _percentiles([item.bright_fraction for item in features], (99, 95))
    joint = [(None, None)]
    if normalization.b > normalization.a:
        scaled = [
            value
            for item in features
            if (value := normalization.scale(item.laplacian_variance)) is not None
        ]
        sharp_values = _percentiles(scaled, (5, 10))
        contrast_values = _percentiles(
            [item.contrast_p90 for item in features], (10, 20)
        )
        joint.extend(product(sharp_values, contrast_values))
    return tuple(
        dict.fromkeys(
            QualityGate(dark, bright, sharpness, contrast)
            for dark, bright, (sharpness, contrast) in product(
                (None, *dark_values), (None, *bright_values), joint
            )
        )
    )


def _estimate_gate(
    gate: QualityGate,
    normalization: SharpnessNormalization,
    samples: Sequence[CalibrationSample],
    baseline_latency: int,
    baseline_useful: int,
) -> GateOutcome:
    suppressed = [
        bool(gate.reasons(sample.quality, normalization)) for sample in samples
    ]
    retained = [
        sample
        for sample, blocked in zip(samples, suppressed, strict=True)
        if not blocked
    ]
    estimated_ns = (
        sum(sample.small_ns for sample in samples)
        + sum(sample.large_ns for sample in retained if sample.escalated)
        + (sum(sample.quality_ns for sample in samples) if gate.enabled else 0)
    )
    useful = sum(sample.useful_caption for sample in retained)
    return GateOutcome(
        gate=gate,
        estimated_latency_ns=estimated_ns,
        useful_captions=useful,
        unsupported_captions=sum(sample.unsupported_caption for sample in retained),
        escalations=sum(sample.escalated for sample in retained),
        suppressed_frames=sum(suppressed),
        suppressed_usable_images=(
            sum(
                sample.evidence_usable is True
                for sample, blocked in zip(samples, suppressed, strict=True)
                if blocked
            )
            if all(sample.evidence_usable is not None for sample in samples)
            else None
        ),
        useful_caption_loss=(baseline_useful - useful) / len(samples),
        estimated_latency_savings_ns=baseline_latency - estimated_ns,
    )


def calibrate_gate(
    samples: Iterable[CalibrationSample], *, require_unusable_evidence=True
) -> CalibrationResult:
    """Select a gate using only reviewed development observations."""
    development = tuple(samples)
    if not development:
        raise ValueError("Gate calibration requires reviewed development observations.")
    if require_unusable_evidence and any(
        sample.evidence_usable is None for sample in development
    ):
        raise ValueError(
            "This calibration mode requires explicit image usability evidence."
        )
    features = [sample.quality for sample in development]
    normalization = SharpnessNormalization.fit(features)
    bins = QualityBins.fit(features)
    baseline_latency = sum(
        sample.small_ns + (sample.large_ns if sample.escalated else 0)
        for sample in development
    )
    baseline_useful = sum(sample.useful_caption for sample in development)
    candidates = tuple(
        _estimate_gate(
            gate, normalization, development, baseline_latency, baseline_useful
        )
        for gate in candidate_gates(features, normalization)
    )
    baseline = candidates[0]
    qualifying = [
        candidate
        for candidate in candidates
        if candidate.gate.enabled and candidate.useful_caption_loss <= 0.02
    ]
    selected = baseline
    if require_unusable_evidence and all(
        sample.evidence_usable for sample in development
    ):
        reason = "no_unusable_development_evidence"
    elif not qualifying:
        reason = "no_gate_within_useful_caption_loss_limit"
    else:
        best = min(
            qualifying,
            key=lambda candidate: (
                candidate.estimated_latency_ns,
                candidate.unsupported_captions,
                candidate.suppressed_usable_images or 0,
            ),
        )
        if best.estimated_latency_savings_ns > 0:
            selected = best
            reason = "estimated_saving"
        else:
            reason = "no_estimated_saving"
    return CalibrationResult(
        normalization=normalization,
        gate=selected.gate,
        bins=bins,
        candidate_count=len(candidates),
        candidates=candidates,
        baseline=baseline,
        selected=selected,
        reason=reason,
        sample_count=len(development),
        uses_human_image_usability=require_unusable_evidence,
    )
