from dataclasses import replace
from math import log1p

import numpy as np
import pytest

from src.quality import (
    QualityFeatures,
    QualityGate,
    SharpnessNormalization,
    measure_quality,
)


def test_quality_uses_rgb_and_explicit_luminance_bounds():
    pixels = np.repeat(
        np.array([[0, 12, 13], [40, 200, 242], [243, 250, 255]], dtype=np.uint8)[
            ..., None
        ],
        3,
        axis=2,
    )
    result = measure_quality(pixels)
    assert result.mean_intensity == pytest.approx(pixels[:, :, 0].mean() / 255)
    assert result.dark_fraction == pytest.approx(2 / 9)
    assert result.bright_fraction == pytest.approx(3 / 9)
    assert result.contrast_p90 == pytest.approx((253 - 4.8) / 255)

    rgb_red = np.full_like(pixels, (255, 0, 0))
    rgb_blue = np.full_like(pixels, (0, 0, 255))
    assert measure_quality(rgb_red).mean_intensity == pytest.approx(76 / 255)
    assert measure_quality(rgb_blue).mean_intensity == pytest.approx(29 / 255)


def test_laplacian_uses_population_variance_of_only_interior_pixels():
    gray = np.array(
        [[2, 70, 8, 2], [7, 15, 50, 20], [45, 23, 0, 8], [4, 7, 3, 10]],
        dtype=np.uint8,
    )
    image = np.repeat(gray[..., None], 3, axis=2)
    expected_responses = [
        70 + 7 + 50 + 23 - 4 * 15,
        8 + 15 + 20 + 0 - 4 * 50,
        15 + 45 + 0 + 7 - 4 * 23,
        50 + 23 + 8 + 3 - 4 * 0,
    ]
    assert measure_quality(image).laplacian_variance == np.var(expected_responses)


def test_sharpness_is_development_scaled_and_gate_uses_strict_thresholds():
    features = [QualityFeatures(raw, 0.5, 0.5, 0.0, 0.1) for raw in range(100)]
    normalizer = SharpnessNormalization.fit(features)
    a, b = np.percentile(np.log1p(np.arange(100)), [5, 95], method="linear")
    assert normalizer.a == pytest.approx(a)
    assert normalizer.b == pytest.approx(b)
    assert normalizer.scale(55) == pytest.approx((log1p(55) - a) / (b - a))
    assert normalizer.scale(0) == 0
    assert normalizer.scale(1e6) == 1

    gate = QualityGate(
        dark_threshold=0.5, sharpness_threshold=0.2, contrast_threshold=0.1
    )
    at_threshold = features[0]
    assert gate.reasons(at_threshold, normalizer) == ()
    blur_and_low_contrast = replace(at_threshold, contrast_p90=0.099)
    assert gate.reasons(blur_and_low_contrast, normalizer) == (
        "low_sharpness_and_contrast",
    )
    assert gate.reasons(blur_and_low_contrast, SharpnessNormalization(0, 0)) == ()
