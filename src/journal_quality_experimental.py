"""Enable automatic quality thresholds with explicit experimental provenance."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.evaluate import read_jsonl
from src.experiment import ADAPTIVE, read_json, write_json
from src.journal_quality import load_quality_package, quality_context
from src.journal_quality_timing import activate_journal_quality
from src.journal_single_training import _digest
from src.quality import QualityFeatures, QualityGate, SharpnessNormalization

PROTOCOL = "experimental_automatic_quality_gate_v1"


def automatic_quality_preset(features):
    normalization = SharpnessNormalization.fit(features)
    if normalization.b <= normalization.a:
        raise ValueError(
            "The automatic sharpness gate requires a varying development range."
        )
    sharpness = [normalization.scale(row.laplacian_variance) for row in features]
    gate = QualityGate(
        sharpness_threshold=float(np.percentile(sharpness, 10, method="linear")),
        contrast_threshold=float(
            np.percentile([row.contrast_p90 for row in features], 20, method="linear")
        ),
    )
    return normalization, gate


def experimental_profile(source, proof, proof_path, *, trial):
    return source | {
        "policy": ADAPTIVE,
        "quality_gate": proof["gate"],
        "normalization": proof["normalization"],
        "quality_gate_mode": "experimental",
        "quality_reviewed": False,
        "quality_timing_trial": trial,
        "quality_calibration": {
            "path": str(proof_path.resolve()),
            "sha256": _digest(proof_path),
        },
        "meaning": "Automatic quality gating is enabled at the user's request. Thresholds use development sharpness and contrast percentiles. Factual usefulness and accuracy effects are unvalidated. Confidence based model escalation and deadline enforcement remain active for retained observations.",
    }


def validate_experimental_quality(profile):
    reference = profile.get("quality_calibration")
    if not reference or _digest(Path(reference["path"])) != reference.get("sha256"):
        raise ValueError(
            "The experimental gate requires its unchanged selection artifact."
        )
    proof = read_json(Path(reference["path"]))
    if (
        proof.get("protocol") != PROTOCOL
        or proof.get("status") != "experimental"
        or profile.get("quality_gate_mode") != "experimental"
        or profile.get("quality_reviewed") is not False
    ):
        raise ValueError(
            "Experimental quality gating must remain explicitly unreviewed."
        )
    observations, metadata, _ = load_quality_package(Path(proof["package_directory"]))
    if (
        _digest(Path(proof["package_directory"]) / "metadata.json")
        != proof["metadata_sha256"]
        or quality_context(profile) != proof["context_sha256"]
        or metadata["context_sha256"] != proof["context_sha256"]
    ):
        raise ValueError(
            "The experimental gate model pair or automatic measurements changed."
        )
    normalization, gate = automatic_quality_preset(
        [QualityFeatures(**row["quality"]) for row in observations]
    )
    if (
        asdict(gate) != proof["gate"]
        or asdict(normalization) != proof["normalization"]
        or asdict(QualityGate(**profile["quality_gate"])) != proof["gate"]
        or asdict(SharpnessNormalization(**profile["normalization"]))
        != proof["normalization"]
    ):
        raise ValueError(
            "Experimental thresholds differ from the declared automatic preset."
        )
    if (
        proof.get("review_count") != 0
        or proof.get("factual_validation") != "unvalidated"
    ):
        raise ValueError(
            "Experimental selection cannot claim completed factual calibration."
        )
    if not profile.get("quality_timing_trial"):
        report = proof.get("runtime_report")
        if (
            not proof.get("ready_for_activation")
            or not report
            or _digest(Path(report["path"])) != report["sha256"]
        ):
            raise ValueError("Verify experimental gate execution before activation.")
        measured = read_json(Path(report["path"]))
        if (
            measured["summary"]["deadline_misses"]
            or measured["summary"]["observations"] != len(observations)
            or not measured["pipeline"]["operational_quality"]
            or measured["pipeline"]["quality_gate"] != proof["gate"]
        ):
            raise ValueError(
                "The experimental gate lacks a matching successful runtime check."
            )
    return proof


def enable_experimental_quality(
    study, directory: Path, *, experimental=False, output_directory=None
):
    from src.journal_workflow import benchmark_observations

    if experimental is not True:
        raise ValueError(
            "Use the explicit experimental option to enable an unreviewed quality gate."
        )
    package = directory / "journal_quality"
    observations, metadata, _ = load_quality_package(package)
    active = directory / "journal_single" / "runtime" / "profile.json"
    source = read_json(active)
    if quality_context(source) != metadata["context_sha256"]:
        raise ValueError(
            "The active model pair changed after automatic quality measurement."
        )
    output = output_directory or package / "experimental_gate"
    if output.exists():
        raise ValueError("Use a new experimental quality output directory.")
    normalization, gate = automatic_quality_preset(
        [QualityFeatures(**row["quality"]) for row in observations]
    )
    proof = {
        "protocol": PROTOCOL,
        "status": "experimental",
        "reason": "user_requested_automatic_quality_gate",
        "package_directory": str(package.resolve()),
        "metadata_sha256": _digest(package / "metadata.json"),
        "context_sha256": metadata["context_sha256"],
        "gate": asdict(gate),
        "normalization": asdict(normalization),
        "threshold_recipe": {
            "sharpness_percentile": 10,
            "contrast_percentile": 20,
            "joint_condition": "and",
            "exposure_cutoffs": "disabled",
        },
        "authorization": "The user requested enabling the gate without further caption review.",
        "review_count": 0,
        "factual_validation": "unvalidated",
        "useful_caption_loss": None,
        "ready_for_activation": False,
        "meaning": "An automatic percentile preset, enabled experimentally with explicit user authorization. Both low normalized sharpness and low contrast are required. Exposure cutoffs remain disabled. These thresholds are not ATI's numerical thresholds and have no demonstrated factual usefulness guarantee. No human review verdicts are inferred or changed.",
    }
    trial_selection = output / "trial" / "selection.json"
    write_json(trial_selection, proof)
    trial_path = trial_selection.parent / "profile.json"
    write_json(
        trial_path, experimental_profile(source, proof, trial_selection, trial=True)
    )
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
    summary = benchmark_observations(
        study._inventory(),
        rows,
        profile_path=trial_path,
        output_directory=output / "inference",
    )
    records = read_jsonl(output / "inference" / "journal.jsonl")
    expected = {row["observation_id"]: row for row in observations}
    if summary["deadline_misses"] or len(records) != len(observations):
        raise ValueError(
            "The experimental gate did not complete its deadline check. The active profile is unchanged."
        )
    for record in records:
        if (
            record["quality_measured"] is not True
            or record["input_pixel_hash"]
            != expected[record["observation_id"]]["input_pixel_hash"]
        ):
            raise ValueError(
                "The experimental gate failed its operational quality check."
            )
        blocked = bool(
            gate.reasons(QualityFeatures(**record["quality"]), normalization)
        )
        if blocked:
            if (
                record["status"] != "abstained"
                or record.get("large") is not None
                or record.get("final_caption") is not None
                or "severely_degraded" not in record["route_reasons"]
            ):
                raise ValueError(
                    "The quality gate failed to suppress escalation and publication."
                )
        elif record["status"] != "candidate":
            raise ValueError("A retained experimental quality entry failed.")
    report_path = output / "inference" / "metadata.json"
    final = proof | {
        "ready_for_activation": True,
        "runtime_report": {
            "path": str(report_path.resolve()),
            "sha256": _digest(report_path),
        },
    }
    final_selection = output / "active" / "selection.json"
    write_json(final_selection, final)
    final_profile = final_selection.parent / "profile.json"
    write_json(
        final_profile, experimental_profile(source, final, final_selection, trial=False)
    )
    result = activate_journal_quality(directory, profile_path=final_profile)
    result.update(
        status="experimental_active",
        reviewed=False,
        gate_abstentions=sum(
            "severely_degraded" in row["route_reasons"] for row in records
        ),
        summary=summary,
        factual_validation="unvalidated",
    )
    write_json(output / "activation.json", result)
    write_json(package / "status.json", result)
    return result
