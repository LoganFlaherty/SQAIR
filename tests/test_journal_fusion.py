from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from src.experiment import SMALL_ONLY, write_json
from src.journal_data import TASK_ID
from src.journal_fusion import (
    FEATURE_DIMENSION,
    scene_features,
)


def test_image_encoder_sees_the_complete_unannotated_scene():
    class Encoder:
        def __call__(self, *, pixel_values):
            self.pixels = pixel_values
            return SimpleNamespace(
                last_hidden_state=pixel_values.mean(dim=1, keepdim=True).expand(
                    -1, FEATURE_DIMENSION, -1, -1
                )
            )

    encoder = Encoder()
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :100, 0] = 255
    image[:, 100:, 2] = 255
    features = scene_features(encoder, [image])
    assert features.shape == (1, 16, FEATURE_DIMENSION)
    assert encoder.pixels.shape == (1, 3, 224, 224)
    assert encoder.pixels[0, 0, 100, 20] == 1
    assert encoder.pixels[0, 2, 100, 200] == 1


def test_default_profile_uses_one_second_and_preserves_the_larger_model(
    tmp_path,
):
    from src.journal_workflow import prepare_single_profile
    from src.vehicle_geometry import GeometryFilter

    model = tmp_path / "journal_review50" / "model"
    write_json(
        model / "model.json",
        {
            "task_id": TASK_ID,
            "completed_steps": 1,
            "feature_version": "object_geometry_regions_and_fact_losses_v1",
        },
    )
    write_json(
        tmp_path / "journal_training" / "metadata.json",
        {"geometry_filter": asdict(GeometryFilter())},
    )
    profile = prepare_single_profile(tmp_path)
    assert profile["small"]["directory"] == str(model.resolve())
    assert profile["deadline_ns"] == 1_000_000_000
    assert profile["policy"] == SMALL_ONLY
    assert profile["large_backend"] == "grounded"
    assert profile["large"]["directory"] == str(
        (tmp_path / "journal_escalation" / "large_model").resolve()
    )
