"""Freeze revised inference settings without changing existing human reviews."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from src.experiment import read_json, write_json, write_jsonl
from src.journal_review_study import _prepared_study, benchmark_review_study
from src.journal_scene_review import (
    SceneReviewSession,
    _check_frozen,
    report_scene_reviews,
)
from src.journal_single_training import _digest
from src.signal_recovery import SignalRecovery


def prepare_review_revision(source: Path, target: Path) -> dict:
    """Reuse frozen weights and reserve a new revision for corrected predictions."""
    source, target = source.resolve(), target.resolve()
    if target.exists() or target.parent != source.parent:
        raise ValueError("Use a new revision directory beside the original study.")
    _prepared_study(source)
    frozen = _check_frozen(source)
    profile = read_json(source / "runtime" / "profile.json")
    model = Path(frozen.get("model_directory", source / "model"))
    data = Path(frozen.get("training_directory", source / "data"))
    if Path(profile["small"]["directory"]).resolve() != model.resolve():
        raise ValueError("The revision must reuse the frozen journal model.")
    profile["geometry_filter"]["minimum_height_fraction"] = 0.075
    profile["signal_recovery"] = asdict(SignalRecovery())
    profile["meaning"] += (
        " Small signal recovery requires matching scene and central crop detections."
        " Crop colors use original pixels and the existing learned color classifier."
        " This revision uses feedback from review scenes and is a development revision."
        " Vehicle positions and proximity flags remain predictions of the journal model."
    )
    target.mkdir(parents=True)
    for name in ("partition.json", "partition.jsonl", "annotation_settings.json"):
        (target / name).write_bytes((source / name).read_bytes())
    write_json(target / "runtime" / "profile.json", profile)
    revised = frozen | {
        "source_directory": str(source),
        "source_frozen_sha256": _digest(source / "frozen.json"),
        "model_directory": str(model.resolve()),
        "training_directory": str(data.resolve()),
        "profile_sha256": _digest(target / "runtime" / "profile.json"),
        "review_role": "development_revision",
        "meaning": (
            "The original weights and training data are unchanged. The inference profile"
            " is frozen before regeneration. Review scene feedback informed these changes,"
            " so revised results are development measurements. Original journals and human"
            " verdicts remain preserved in the source study."
        ),
    }
    write_json(target / "frozen.json", revised)
    return revised


def carry_unchanged_reviews(source: Path, target: Path) -> dict:
    """Copy human verdicts only when image pixels and complete predictions match."""
    old = SceneReviewSession(source).snapshot()
    new = SceneReviewSession(target).snapshot()
    old_reviews = {row["observation_id"]: row for row in old["reviews"]}
    rows, carried = [], []
    for row in new["reviews"]:
        previous = old_reviews.get(row["observation_id"])
        if (
            not row["human_reviewed"]
            and previous is not None
            and previous["human_reviewed"]
            and all(
                row[key] == previous[key]
                for key in ("input_pixel_hash", "prediction_sha256")
            )
        ):
            row = previous.copy()
            carried.append(row["observation_id"])
        rows.append(row)
    write_jsonl(target / "review" / "judgments.jsonl", rows)
    transfer = {
        "source_directory": str(source.resolve()),
        "source_reviews_sha256": _digest(source / "review" / "judgments.jsonl"),
        "carried_observation_ids": carried,
        "meaning": (
            "Only explicit human verdicts on identical image pixels and complete predictions"
            " are carried forward. Changed predictions remain pending. The source is unchanged."
        ),
    }
    write_json(target / "review" / "carried_reviews.json", transfer)
    return transfer


def revise_review_study(
    study, directory: Path, *, output_directory: Path | None = None
):
    source = directory / "journal_review50"
    target = output_directory
    if target is None:
        revision = 2
        target = directory / f"journal_review50_revision{revision}"
        while target.exists():
            revision += 1
            target = directory / f"journal_review50_revision{revision}"
    prepare_review_revision(source, target)
    summary = benchmark_review_study(study, directory, review_directory=target)
    transfer = carry_unchanged_reviews(source, target)
    return {
        "directory": str(target.resolve()),
        "benchmark": summary,
        "carried_reviews": len(transfer["carried_observation_ids"]),
        "manual_review": report_scene_reviews(target)["summary"],
    }
