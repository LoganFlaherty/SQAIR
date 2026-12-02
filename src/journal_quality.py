"""Bind quality gate calibration to reviewed journals and the current model pair."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PIL import __version__ as pillow_version

from src.evaluate import read_jsonl
from src.experiment import (
    ADAPTIVE,
    UNCERTAINTY_ONLY,
    read_json,
    write_json,
    write_jsonl,
)
from src.journal_single_training import _digest
from src.quality import (
    QUALITY_VIEW_VERSION,
    CalibrationSample,
    QualityFeatures,
    QualityGate,
    SharpnessNormalization,
    calibrate_gate,
    measure_quality,
    quality_pixels,
)
from src.study_data import pixel_hash

PROTOCOL = "reviewed_journal_quality_gate_v1"
OUTCOMES = ("useful", "unsupported", "uninformative", "unclear")


def signature(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def quality_context(profile: dict) -> str:
    """Bind calibration to weights, observations, routing and quality preprocessing."""
    keys = (
        "schema",
        "task_id",
        "small_backend",
        "large_backend",
        "small",
        "large",
        "detector_directory",
        "color_directory",
        "geometry_filter",
        "routing",
        "signal_recovery",
        "quality_size",
        "image_memory_format",
        "detector_memory_format",
        "deadline_ns",
    )
    weights = {}
    for role in ("small", "large"):
        model = profile.get(role, {})
        if "directory" in model:
            for name in ("network.pt", "model.json"):
                path = Path(model["directory"]) / name
                weights[f"{role}/{name}"] = _digest(path)
    for key in ("detector_directory", "color_directory"):
        if profile.get(key):
            for path in sorted(Path(profile[key]).iterdir()):
                if path.is_file():
                    weights[f"{key}/{path.name}"] = _digest(path)
    return signature(
        {
            "profile": {key: profile.get(key) for key in keys},
            "weights": weights,
            "quality_definition": QUALITY_VIEW_VERSION,
            "versions": {
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "pillow": pillow_version,
            },
        }
    )


def load_quality_package(directory: Path, *, check_models=True):
    metadata = read_json(directory / "metadata.json")
    if metadata.get("protocol") != PROTOCOL:
        raise ValueError("Use a journal quality development package.")
    source = Path(metadata["source_directory"]).resolve()
    if not source.is_relative_to(directory.resolve().parent):
        raise ValueError(
            "Quality source scenes must remain within the study workspace."
        )
    checks = (
        (directory / "observations.jsonl", "observations_sha256"),
        (directory / "source_profile.json", "profile_sha256"),
        (source / "inference" / "journal.jsonl", "source_journal_sha256"),
        (source / "frozen.json", "source_frozen_sha256"),
    )
    if any(_digest(path) != metadata[key] for path, key in checks):
        raise ValueError(
            "Quality calibration observations or source predictions changed."
        )
    profile = read_json(directory / "source_profile.json")
    if check_models and quality_context(profile) != metadata["context_sha256"]:
        raise ValueError(
            "The quality calibration model pair or input settings changed."
        )
    observations = read_jsonl(directory / "observations.jsonl")
    if len(observations) != metadata["observations"] or len(
        {row["observation_id"] for row in observations}
    ) != len(observations):
        raise ValueError("Quality calibration scene identities are inconsistent.")
    if not observations:
        raise ValueError("Quality calibration requires development observations.")
    if check_models:
        for row in observations:
            frame = (source / row["frame_path"]).resolve()
            if (
                not frame.is_relative_to(source)
                or _digest(frame) != row["frame_sha256"]
            ):
                raise ValueError("A quality calibration frame changed.")
    return observations, metadata, profile


def prepare_journal_quality(
    directory: Path, *, source_directory=None, output_directory=None
):
    from src.journal_scene_review import SceneReviewSession

    source = (source_directory or directory / "journal_review50_adaptive").resolve()
    output = (output_directory or directory / "journal_quality").resolve()
    if output.exists():
        _, metadata, _ = load_quality_package(output)
        return (
            upgrade_quality_review(output)
            if metadata.get("review_mode") != "caption_only"
            else metadata
        )
    session = SceneReviewSession(source)
    profile_path = source / "runtime" / "profile.json"
    profile = read_json(profile_path)
    if (
        profile.get("policy") not in (ADAPTIVE, UNCERTAINTY_ONLY)
        or QualityGate(**profile.get("quality_gate", {})).enabled
    ):
        raise ValueError(
            "Quality selection requires an ungated adaptive development journal."
        )
    if not source.is_relative_to(output.parent):
        raise ValueError("Place the quality package beside its source study.")
    records = {
        row["observation_id"]: row
        for row in read_jsonl(source / "inference" / "journal.jsonl")
    }
    observations = []
    for scene in session.scenes:
        record = records[scene["observation_id"]]
        frame = cv2.imdecode(
            np.frombuffer(
                session.image_path(scene["observation_id"]).read_bytes(), np.uint8
            ),
            1,
        )
        if frame is None:
            raise ValueError("A quality development frame could not be decoded.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if pixel_hash(rgb) != scene["input_pixel_hash"]:
            raise ValueError("A quality development frame changed its original pixels.")
        started = perf_counter_ns()
        view = quality_pixels(
            rgb, tuple(profile["quality_size"]) if profile.get("quality_size") else None
        )
        features = asdict(measure_quality(view))
        diagnostic_cost = perf_counter_ns() - started
        if record.get("quality") is not None and any(
            not np.isclose(features[key], record["quality"][key], rtol=1e-9, atol=1e-9)
            for key in features
        ):
            raise ValueError(
                "Historical quality measurements use different input pixels or preprocessing."
            )
        old_cost = record.get("worker_timings_ns", {}).get("quality", 0)
        if record.get("quality") is None:
            old_cost = 0
        large_cost = (record.get("large") or {}).get("elapsed_ns") or 0
        common_cost = record["timings_ns"]["total"] - old_cost - large_cost
        if common_cost < 0:
            raise ValueError("The journal component timings are inconsistent.")
        observations.append(
            scene
            | {
                "frame_sha256": _digest(session.image_path(scene["observation_id"])),
                "quality": features,
                "quality_input_size": [view.shape[1], view.shape[0]],
                "costs_ns": {
                    "common": common_cost,
                    "large": large_cost,
                    "quality": old_cost or diagnostic_cost,
                },
                "quality_cost_source": "historical_worker"
                if old_cost
                else "diagnostic_after_run",
                "baseline_escalated": record.get("large") is not None,
                "baseline_total_ns": record["timings_ns"]["total"],
            }
        )
    output.mkdir(parents=True)
    (output / "source_profile.json").write_bytes(profile_path.read_bytes())
    write_jsonl(output / "observations.jsonl", observations)
    write_jsonl(
        output / "reviews.jsonl",
        [
            {
                key: row[key]
                for key in ("observation_id", "input_pixel_hash", "prediction_sha256")
            }
            | {
                "evidence_usable": None,
                "quality_reviewed": False,
                "quality_reviewed_at": None,
                "caption_outcome": None,
                "caption_reviewed_at": None,
                "notes": "",
            }
            for row in observations
        ],
    )
    metadata = {
        "protocol": PROTOCOL,
        "observations": len(observations),
        "source_directory": str(source),
        "source_journal_sha256": _digest(source / "inference" / "journal.jsonl"),
        "source_frozen_sha256": _digest(source / "frozen.json"),
        "observations_sha256": _digest(output / "observations.jsonl"),
        "profile_sha256": _digest(output / "source_profile.json"),
        "context_sha256": quality_context(profile),
        "review_role": "development_calibration",
        "review_mode": "caption_only",
        "meaning": "The existing scene set is reused for quality development. Image statistics and sharpness normalization are automatic. Human review judges only generated journal correctness and usefulness. Historical quality overhead is removed from baseline estimates and added only for enabled gate candidates. Original images, journals and previous human answers are preserved. These development scenes are not an untouched test set. No factual judgments are filled automatically.",
    }
    write_json(output / "metadata.json", metadata)
    return metadata


def quality_review_summary(rows, *, caption_only=False):
    quality_pending = (
        0 if caption_only else sum(not row["quality_reviewed"] for row in rows)
    )
    caption_pending = sum(row["caption_outcome"] is None for row in rows)
    unclear = sum(
        (
            not caption_only
            and row["quality_reviewed"]
            and row["evidence_usable"] is None
        )
        or row["caption_outcome"] == "unclear"
        for row in rows
    )
    return {
        "observations": len(rows),
        "quality_pending": quality_pending,
        "manual_image_quality_required": not caption_only,
        "caption_pending": caption_pending,
        "unclear": unclear,
        "ready": not (quality_pending or caption_pending or unclear),
    }


def reviewed_quality_rows(directory: Path, observations):
    caption_only = (
        read_json(directory / "metadata.json").get("review_mode") == "caption_only"
    )
    rows = read_jsonl(directory / "reviews.jsonl")
    expected = {row["observation_id"]: row for row in observations}
    if len(rows) != len(expected) or {row["observation_id"] for row in rows} != set(
        expected
    ):
        raise ValueError("Quality review scene membership changed.")
    for row in rows:
        source = expected[row["observation_id"]]
        if any(
            row.get(key) != source[key]
            for key in ("input_pixel_hash", "prediction_sha256")
        ):
            raise ValueError(
                "Quality judgments refer to different predictions or pixels."
            )
        if (
            type(row.get("quality_reviewed")) is not bool
            or row.get("evidence_usable") is not None
            and type(row["evidence_usable"]) is not bool
        ):
            raise ValueError("Quality usability must be an explicit human judgment.")
        if (
            row.get("caption_outcome") not in (*OUTCOMES, None)
            or not isinstance(row.get("notes"), str)
            or len(row["notes"]) > 4096
        ):
            raise ValueError("Quality caption judgments are invalid.")
        if (
            not row["quality_reviewed"]
            and (
                row["evidence_usable"] is not None
                or row["quality_reviewed_at"] is not None
                or (not caption_only and row["caption_outcome"] is not None)
            )
        ) or row["quality_reviewed"] != bool(row["quality_reviewed_at"]):
            raise ValueError("Review image usability before judging its journal.")
        if (row["caption_outcome"] is not None) != bool(row["caption_reviewed_at"]):
            raise ValueError("Caption judgments require a saved human review time.")
        if row["caption_outcome"] == "useful" and (
            (not caption_only and row["evidence_usable"] is not True)
            or not source["has_caption"]
        ):
            raise ValueError(
                "A useful supported journal requires usable visible evidence and a published caption."
            )
    return rows


def upgrade_quality_review(directory: Path):
    """Preserve earlier human answers while removing the required usability step."""
    observations, metadata, _ = load_quality_package(directory)
    reviewed_quality_rows(directory, observations)
    if metadata.get("review_mode") == "caption_only":
        return metadata
    if (directory / "calibration").exists():
        raise ValueError(
            "Use a new automatic quality review package after an earlier calibration."
        )
    backup = directory / "metadata_before_automatic_quality.json"
    if backup.exists():
        raise ValueError(
            "The automatic quality review migration already has an archive."
        )
    backup.write_bytes((directory / "metadata.json").read_bytes())
    metadata.update(
        review_mode="caption_only",
        previous_metadata_sha256=_digest(backup),
        meaning="Image quality statistics and sharpness normalization are measured automatically. Human review judges journal correctness and usefulness only. Earlier image usability answers remain preserved as optional provenance and are not required for selection. Original images, journals and human caption answers are unchanged. These are development scenes rather than an untouched test set.",
    )
    write_json(directory / "metadata.json", metadata)
    return metadata


def write_quality_profile(output: Path, source_profile, proof, proof_path: Path):
    profile = source_profile | {
        "policy": ADAPTIVE,
        "quality_gate": proof["gate"],
        "normalization": proof["normalization"],
        "quality_reviewed": True,
        "quality_timing_trial": proof["status"] == "estimated",
        "quality_calibration": {
            "path": str(proof_path.resolve()),
            "sha256": _digest(proof_path),
        },
    }
    write_json(output / "profile.json", profile)
    return profile


def pending_quality_status(directory: Path, summary, *, caption_only):
    active_path = directory.parent / "journal_single/runtime/profile.json"
    active = read_json(active_path) if active_path.is_file() else {}
    return {
        "status": "waiting_for_manual_caption_review"
        if caption_only
        else "waiting_for_manual_quality_review",
        "review": summary,
        "gate_enabled": QualityGate(**active.get("quality_gate", {})).enabled,
        "active_gate_mode": active.get(
            "quality_gate_mode",
            "reviewed" if active.get("quality_reviewed") else "disabled",
        ),
        "new_reviewed_selection_ready": False,
    }


def calibrate_journal_quality(directory: Path, *, output_directory=None):
    observations, metadata, profile = load_quality_package(directory)
    rows = reviewed_quality_rows(directory, observations)
    caption_only = metadata.get("review_mode") == "caption_only"
    summary = quality_review_summary(rows, caption_only=caption_only)
    if not summary["ready"]:
        status = pending_quality_status(directory, summary, caption_only=caption_only)
        write_json(directory / "status.json", status)
        return status
    output = output_directory or directory / "calibration"
    if output.exists():
        raise ValueError("Use a new quality calibration directory.")
    by_id = {row["observation_id"]: row for row in rows}
    samples = []
    for scene in observations:
        row = by_id[scene["observation_id"]]
        samples.append(
            CalibrationSample(
                quality=QualityFeatures(**scene["quality"]),
                evidence_usable=None if caption_only else row["evidence_usable"],
                useful_caption=row["caption_outcome"] == "useful",
                unsupported_caption=row["caption_outcome"] == "unsupported",
                escalated=scene["baseline_escalated"],
                small_ns=scene["costs_ns"]["common"],
                large_ns=scene["costs_ns"]["large"],
                quality_ns=scene["costs_ns"]["quality"],
            )
        )
    result = calibrate_gate(samples, require_unusable_evidence=not caption_only)
    proof = {
        "protocol": PROTOCOL,
        "status": "estimated" if result.gate.enabled else "disabled",
        "reason": result.reason,
        "ready_for_activation": not result.gate.enabled,
        "context_sha256": metadata["context_sha256"],
        "package_directory": str(directory.resolve()),
        "metadata_sha256": _digest(directory / "metadata.json"),
        "reviews_sha256": _digest(directory / "reviews.jsonl"),
        "review_count": len(rows),
        "gate": asdict(result.gate),
        "normalization": asdict(result.normalization),
        "calibration": asdict(result),
        "review_mode": metadata.get("review_mode", "image_and_caption"),
        "meaning": "Gates use automatically measured image statistics and are replayed over identical stored adaptive captions. Manual reviews judge caption correctness and usefulness. Selection permits at most two percentage points of useful caption loss and requires positive estimated savings. Enabled selections require fresh paired timing before activation. Missing image usability labels are not inferred or counted as human judgments.",
    }
    proof_path = output / "selection.json"
    write_json(proof_path, proof)
    write_quality_profile(output, profile, proof, proof_path)
    write_json(
        directory / "status.json",
        {
            "status": proof["status"],
            "reason": proof["reason"],
            "selection": str(proof_path.resolve()),
        },
    )
    return proof


def validate_quality_calibration(profile: dict):
    if profile.get("quality_gate_mode") == "experimental":
        from src.journal_quality_experimental import validate_experimental_quality

        return validate_experimental_quality(profile)
    if profile.get("quality_reviewed") is not True:
        raise ValueError("Quality calibration requires completed human review.")
    reference = profile.get("quality_calibration")
    if not reference or _digest(Path(reference["path"])) != reference.get("sha256"):
        raise ValueError(
            "The quality gate requires its unchanged reviewed calibration artifact."
        )
    proof = read_json(Path(reference["path"]))
    if proof.get("protocol") != PROTOCOL or proof.get("status") not in (
        "estimated",
        "disabled",
        "verified",
    ):
        raise ValueError("Use a reviewed journal quality selection.")
    directory = Path(proof["package_directory"])
    observations, metadata, _ = load_quality_package(directory)
    rows = reviewed_quality_rows(directory, observations)
    if (
        not quality_review_summary(
            rows, caption_only=metadata.get("review_mode") == "caption_only"
        )["ready"]
        or len(rows) != proof["review_count"]
        or _digest(directory / "reviews.jsonl") != proof["reviews_sha256"]
        or _digest(directory / "metadata.json") != proof["metadata_sha256"]
    ):
        raise ValueError("The reviewed quality evidence changed after calibration.")
    if (
        quality_context(profile) != proof["context_sha256"]
        or metadata["context_sha256"] != proof["context_sha256"]
    ):
        raise ValueError(
            "The quality gate was calibrated for a different model pair or input pipeline."
        )
    if (
        asdict(QualityGate(**profile.get("quality_gate", {}))) != proof["gate"]
        or asdict(SharpnessNormalization(**profile["normalization"]))
        != proof["normalization"]
    ):
        raise ValueError(
            "The quality thresholds or normalization differ from reviewed calibration."
        )
    if (
        QualityGate(**proof["gate"]).enabled
        and proof["status"] == "estimated"
        and not profile.get("quality_timing_trial", False)
    ):
        raise ValueError(
            "An estimated quality gate must pass fresh timing before activation."
        )
    if proof["status"] == "disabled" and QualityGate(**proof["gate"]).enabled:
        raise ValueError("A disabled quality selection cannot enable a gate.")
    if proof["status"] == "verified" or proof.get("timing_report"):
        timing = proof.get("timing_report")
        if not timing or _digest(Path(timing["path"])) != timing["sha256"]:
            raise ValueError("The paired quality timing evidence changed.")
        report = read_json(Path(timing["path"]))
        if (
            report["context_sha256"] != proof["context_sha256"]
            or proof["status"] == "verified"
            and (not report["gate_qualified"] or report["repetitions"] < 3)
        ):
            raise ValueError(
                "The quality gate lacks a qualifying paired timing result."
            )
    return proof
