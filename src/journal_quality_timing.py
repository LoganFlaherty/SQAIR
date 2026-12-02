"""Verify quality savings with fresh paired execution before activating a gate."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from src.evaluate import read_jsonl
from src.experiment import ADAPTIVE, UNCERTAINTY_ONLY, read_json, write_json
from src.journal_quality import (
    load_quality_package,
    pending_quality_status,
    quality_context,
    quality_review_summary,
    reviewed_quality_rows,
    validate_quality_calibration,
    write_quality_profile,
)
from src.journal_single_training import _digest
from src.quality import QualityGate


def quality_timing_outcome(
    observations, reviews, runs, *, image_usability_reviewed=True
):
    expected = {row["observation_id"]: row for row in observations}
    judgments = {row["observation_id"]: row for row in reviews}
    if not runs:
        raise ValueError("Quality timing requires paired observations.")
    totals = {
        "baseline_ns": 0,
        "quality_ns": 0,
        "baseline_useful": 0,
        "quality_useful": 0,
        "baseline_misses": 0,
        "quality_misses": 0,
        "suppressed": 0,
        "suppressed_usable": 0,
    }
    consistent = True
    for baseline, gated in runs:
        if any(
            len(rows) != len(expected)
            or {row["observation_id"] for row in rows} != set(expected)
            for rows in (baseline, gated)
        ):
            raise ValueError("Paired quality timing changed development membership.")
        by_id = {row["observation_id"]: row for row in gated}
        for base in baseline:
            identity = base["observation_id"]
            candidate, scene, review = (
                by_id[identity],
                expected[identity],
                judgments[identity],
            )
            if (
                base.get("quality") is not None
                or base.get("quality_measured") is not False
                or base["worker_timings_ns"]["quality"] != 0
            ):
                raise ValueError(
                    "The comparison baseline must omit all operational quality computation."
                )
            if candidate.get("quality_measured") is not True:
                raise ValueError(
                    "The quality policy must measure its declared input quality."
                )
            if any(
                row.get("input_pixel_hash") != scene["input_pixel_hash"]
                for row in (base, candidate)
            ):
                raise ValueError("A paired quality timing observation changed pixels.")
            caption = scene["caption"] if scene["has_caption"] else None
            blocked = "severely_degraded" in candidate["route_reasons"]
            consistent &= base["final_caption"] == caption and (
                blocked or candidate["final_caption"] == caption
            )
            if blocked and (
                candidate.get("large") is not None
                or candidate["final_caption"] is not None
            ):
                raise ValueError(
                    "A quality abstention must suppress escalation and publication."
                )
            useful = review["caption_outcome"] == "useful"
            totals["baseline_ns"] += base["timings_ns"]["total"]
            totals["quality_ns"] += candidate["timings_ns"]["total"]
            totals["baseline_useful"] += (
                useful
                and base["final_caption"] == caption
                and not base["deadline_missed"]
            )
            totals["quality_useful"] += (
                useful
                and candidate["final_caption"] == caption
                and not candidate["deadline_missed"]
                and not blocked
            )
            totals["baseline_misses"] += base["deadline_missed"]
            totals["quality_misses"] += candidate["deadline_missed"]
            totals["suppressed"] += blocked
            totals["suppressed_usable"] += blocked and review["evidence_usable"] is True
    attempts = len(expected) * len(runs)
    loss = (totals["baseline_useful"] - totals["quality_useful"]) / attempts
    saving = totals["baseline_ns"] - totals["quality_ns"]
    if not image_usability_reviewed:
        totals["suppressed_usable"] = None
    reason = (
        "predictions_changed_since_review"
        if not consistent
        else "observed_useful_caption_loss"
        if loss > 0.02
        else "deadline_regression"
        if totals["quality_misses"] > totals["baseline_misses"]
        else "measured_saving"
        if saving > 0
        else "no_measured_saving"
    )
    return totals | {
        "attempts_per_policy": attempts,
        "repetitions": len(runs),
        "useful_caption_loss": loss,
        "measured_savings_ns": saving,
        "mean_baseline_ms": totals["baseline_ns"] / attempts / 1e6,
        "mean_quality_ms": totals["quality_ns"] / attempts / 1e6,
        "gate_qualified": reason == "measured_saving",
        "reason": reason,
    }


def verify_journal_quality(
    study, directory: Path, *, selection_path=None, output_directory=None, repetitions=3
):
    from src.journal_workflow import benchmark_observations

    if type(repetitions) is not int or repetitions < 3:
        raise ValueError("Use at least three paired serial timing repetitions.")
    observations, metadata, source_profile = load_quality_package(directory)
    reviews = reviewed_quality_rows(directory, observations)
    selection = selection_path or directory / "calibration" / "selection.json"
    if not selection.exists():
        summary = quality_review_summary(
            reviews, caption_only=metadata.get("review_mode") == "caption_only"
        )
        if not summary["ready"]:
            return pending_quality_status(
                directory,
                summary,
                caption_only=metadata.get("review_mode") == "caption_only",
            )
        raise ValueError("Calibrate the completed quality reviews before fresh timing.")
    trial_profile = read_json(selection.parent / "profile.json")
    if (
        Path(trial_profile["quality_calibration"]["path"]).resolve()
        != selection.resolve()
    ):
        raise ValueError("Time the profile attached to this quality selection.")
    proof = validate_quality_calibration(trial_profile)
    if not QualityGate(**proof["gate"]).enabled:
        return {
            "status": "disabled",
            "reason": proof["reason"],
            "profile": str((selection.parent / "profile.json").resolve()),
        }
    output = output_directory or selection.parent / "timing"
    if output.exists():
        raise ValueError("Use a new paired quality timing directory.")
    baseline_profile = trial_profile | {
        "policy": UNCERTAINTY_ONLY,
        "quality_gate": {},
        "quality_reviewed": False,
        "quality_timing_trial": False,
    }
    baseline_profile.pop("quality_calibration", None)
    baseline_path = output / "baseline_profile.json"
    write_json(baseline_path, baseline_profile)
    rows = [
        {
            key: row[key]
            for key in (
                "observation_id",
                "sequence_id",
                "timestamp_raw",
                "input_pixel_hash",
            )
        }
        | {"split": "development"}
        for row in observations
    ]
    inventory = study._inventory()
    runs = []
    orders = []
    for repeat in range(repetitions):
        policies = (
            (UNCERTAINTY_ONLY, ADAPTIVE)
            if repeat % 2 == 0
            else (ADAPTIVE, UNCERTAINTY_ONLY)
        )
        orders.append(list(policies))
        result = {}
        for policy in policies:
            destination = output / f"repeat_{repeat + 1:02d}_{policy}"
            benchmark_observations(
                inventory,
                rows,
                profile_path=baseline_path
                if policy == UNCERTAINTY_ONLY
                else selection.parent / "profile.json",
                output_directory=destination,
                policy=policy,
            )
            result[policy] = read_jsonl(destination / "journal.jsonl")
        runs.append((result[UNCERTAINTY_ONLY], result[ADAPTIVE]))
    validate_quality_calibration(trial_profile)
    measured = quality_timing_outcome(
        observations,
        reviews,
        runs,
        image_usability_reviewed=metadata.get("review_mode") != "caption_only",
    )
    measured.update(
        policy_orders=orders,
        selection_sha256=_digest(selection),
        context_sha256=proof["context_sha256"],
        meaning="Fresh serial execution includes decoding, image processing, both models when selected, lossless frame storage and journal writing. Policy order alternates across repetitions. Caption judgments apply only while regenerated predictions match the reviewed outputs. An enabled gate requires positive measured savings, no deadline regression and at most two percentage points of useful caption loss.",
    )
    report_path = output / "report.json"
    write_json(report_path, measured)
    final = proof | {
        "status": "verified" if measured["gate_qualified"] else "disabled",
        "reason": measured["reason"],
        "ready_for_activation": True,
        "gate": proof["gate"] if measured["gate_qualified"] else asdict(QualityGate()),
        "timing_report": {
            "path": str(report_path.resolve()),
            "sha256": _digest(report_path),
        },
    }
    final_path = output / "verified" / "selection.json"
    write_json(final_path, final)
    write_quality_profile(final_path.parent, source_profile, final, final_path)
    write_json(
        directory / "status.json",
        {
            "status": final["status"],
            "reason": final["reason"],
            "selection": str(final_path.resolve()),
        },
    )
    return measured | {"profile": str((final_path.parent / "profile.json").resolve())}


def activate_journal_quality(directory: Path, *, profile_path: Path):
    profile = read_json(profile_path)
    proof = validate_quality_calibration(profile)
    if not proof.get("ready_for_activation") or profile.get("quality_timing_trial"):
        raise ValueError(
            "Complete quality review and any required fresh timing before activation."
        )
    active = directory / "journal_single" / "runtime" / "profile.json"
    if quality_context(read_json(active)) != proof["context_sha256"]:
        raise ValueError("The active model pair changed after quality calibration.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup = active.parent.parent / f"runtime_before_quality_{stamp}" / "profile.json"
    backup.parent.mkdir(parents=True)
    backup.write_bytes(active.read_bytes())
    pending = active.with_suffix(".json.pending")
    pending.write_bytes(profile_path.read_bytes())
    pending.replace(active)
    return {
        "profile": str(active.resolve()),
        "previous_profile": str(backup.resolve()),
        "gate_enabled": QualityGate(**proof["gate"]).enabled,
        "reason": proof["reason"],
    }
