"""Fit and measure a larger journal expert without using human review scenes."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.experiment import read_json, write_json, write_jsonl
from src.journal_grounded_training import (
    _load_data,
    score_grounded_records,
    train_grounded_journal,
)
from src.journal_grounding import GroundedJournalModel
from src.journal_review_study import _prepared_study
from src.journal_single_training import _digest

LARGE_LANGUAGE = {
    "model_id": "google/t5-efficient-small",
    "revision": "9623a7c355f7d8a02decdac906eeceb63d7fb33f",
}


def prepare_escalation(directory: Path):
    source = directory / "journal_review50"
    target = directory / "journal_escalation" / "data"
    if target.exists():
        _load_data(target)
        return read_json(target / "metadata.json")
    partition, _ = _prepared_study(source)
    rows, metadata, tensors = _load_data(source / "data", allow_empty_validation=True)
    original = rows["train"]
    held_sequences = {
        row["sequence_id"] for row in partition if row["split"] != "train"
    }
    if rows["validation"] or any(
        row["sequence_id"] in held_sequences for row in original
    ):
        raise ValueError(
            "Escalation fitting must exclude complete manual review sequences."
        )
    counts = Counter(row["sequence_id"] for row in original)
    ordered = sorted(
        counts,
        key=lambda sequence: hashlib.sha256(f"5037:{sequence}".encode()).hexdigest(),
    )
    validation, total = set(), 0
    for sequence in ordered:
        if total >= len(original) * 0.2:
            break
        validation.add(sequence)
        total += counts[sequence]
    indices = {
        "train": [
            i for i, row in enumerate(original) if row["sequence_id"] not in validation
        ],
        "validation": [
            i for i, row in enumerate(original) if row["sequence_id"] in validation
        ],
    }
    order = indices["train"] + indices["validation"]
    for split, selected in indices.items():
        write_jsonl(
            target / f"{split}.jsonl",
            [original[index] | {"split": split} for index in selected],
        )
    scenes = target / "scene_features"
    scenes.mkdir(parents=True)
    np.savez_compressed(
        scenes / "features.npz", features=tensors["features"][order].numpy()
    )
    scene_metadata = {
        "feature_version": "whole_rgb224_mobilenet_grid4_v1",
        "features_sha256": _digest(scenes / "features.npz"),
        "source_metadata_sha256": metadata["scene_features_metadata_sha256"],
        "frame_counts": {key: len(value) for key, value in indices.items()},
    }
    write_json(scenes / "metadata.json", scene_metadata)
    np.savez_compressed(
        target / "features.npz",
        **{
            key: value[order].numpy()
            for key, value in tensors.items()
            if key != "features"
        },
    )
    result = metadata | {
        "selection_strategy": "separate_development_sequences",
        "source_training_metadata_sha256": _digest(source / "data" / "metadata.json"),
        "scene_features_directory": str(scenes.resolve()),
        "scene_features_metadata_sha256": _digest(scenes / "metadata.json"),
        "features_sha256": _digest(target / "features.npz"),
        "datasets": {split: _digest(target / f"{split}.jsonl") for split in indices},
        "frame_counts": scene_metadata["frame_counts"],
        "training_sequences": sorted(set(counts) - validation),
        "validation_sequences": sorted(validation),
        "meaning": "A new larger journal expert starts from pretrained language weights. Development sequences are separate from its fitting sequences. All fifty human review scenes and their complete sequences remain excluded. The existing small model has seen these development sequences, so comparisons are development diagnostics rather than independent small model accuracy estimates. Automatic geometry targets remain unverified.",
    }
    write_json(target / "metadata.json", result)
    _load_data(target)
    return result


def train_escalation(directory: Path, *, epochs=4, max_steps=None):
    prepare_escalation(directory)
    return train_grounded_journal(
        directory,
        epochs=epochs,
        max_steps=max_steps,
        data_directory=directory / "journal_escalation" / "data",
        output_directory=directory / "journal_escalation" / "large_model",
        language_model=LARGE_LANGUAGE,
    )


def measure_escalation(directory: Path, *, output_directory: Path | None = None):
    target = directory / "journal_escalation"
    output = output_directory or target / "development"
    if output.exists():
        raise ValueError("Use a new development measurement directory.")
    rows, _, tensors = _load_data(target / "data")
    trained = read_json(target / "large_model" / "model.json")
    if not trained["complete"]:
        raise ValueError("Finish larger model training before measuring escalation.")
    active = read_json(directory / "journal_single" / "runtime" / "profile.json")
    torch.set_num_threads(6)
    small = GroundedJournalModel(Path(active["small"]["directory"]))
    large = GroundedJournalModel(
        target / "large_model", image_encoder=small.image_encoder
    )
    offset = len(rows["train"])

    def generate(model, row, index):
        return model.generate_features(
            tensors["features"][index : index + 1],
            tensors["crops"][index : index + 1],
            tensors["geometry"][index : index + 1],
            tensors["object_mask"][index : index + 1],
            row["objects"],
            deadline_ns=perf_counter_ns() + 5_000_000_000,
        )

    for model in (small, large):
        generate(model, rows["validation"][0], offset)
    records = []
    for position, row in enumerate(rows["validation"]):
        index = offset + position
        result = {
            "observation_id": row["observation_id"],
            "sequence_id": row["sequence_id"],
            "target_facts": row["target_facts"],
        }
        for role, model in (("small", small), ("large", large)):
            generated = generate(model, row, index)
            result[role] = {
                "generated_facts": (generated.structured_output or {}).get(
                    "journal_facts"
                ),
                "confidence": generated.evidence_score,
                "elapsed_ns": generated.elapsed_ns,
                "error": generated.error,
            }
        records.append(result)
        if (position + 1) % 10 == 0:
            print(
                f"Escalation development {position + 1}/{len(rows['validation'])}.",
                flush=True,
            )
    models = {}
    for role in ("small", "large"):
        elapsed = np.array([row[role]["elapsed_ns"] / 1e6 for row in records])
        models[role] = {
            "architecture": (small if role == "small" else large).metadata()[
                "architecture"
            ],
            "automatic_target_agreement": score_grounded_records(
                [
                    {
                        "target_facts": row["target_facts"],
                        "generated_facts": row[role]["generated_facts"],
                    }
                    for row in records
                ]
            ),
            "latency": {
                "median_ms": float(np.median(elapsed)),
                "p95_ms": float(np.percentile(elapsed, 95)),
                "maximum_ms": float(elapsed.max()),
            },
        }
    budget = (
        math.ceil(max(row["large"]["elapsed_ns"] for row in records) * 1.25)
        + 20_000_000
    )
    routes = {}
    for threshold in (0.8, 0.85, 0.9, 0.95):
        selected = [
            "small"
            if row["small"]["confidence"] is not None
            and row["small"]["confidence"] >= threshold
            else "large"
            for row in records
        ]
        routes[str(threshold)] = {
            "escalations": selected.count("large"),
            "automatic_target_agreement": score_grounded_records(
                [
                    {
                        "target_facts": row["target_facts"],
                        "generated_facts": row[role]["generated_facts"],
                    }
                    for row, role in zip(records, selected, strict=True)
                ]
            ),
        }
    report = {
        "large_budget_ns": budget,
        "models": models,
        "routes": routes,
        "small_directory": active["small"]["directory"],
        "small_weights_sha256": small.profile["weights_sha256"],
        "large_weights_sha256": large.profile["weights_sha256"],
        "data_metadata_sha256": _digest(target / "data" / "metadata.json"),
        "meaning": "Model only timing uses cached features after warmup. It does not establish the complete observation deadline. Automatic targets measure annotation agreement rather than verified factual accuracy. The larger model excludes these development sequences from fitting. The existing small model has seen them. Routing scores are uncalibrated fact probabilities. All manual review scenes remain excluded.",
    }
    write_jsonl(output / "records.jsonl", records)
    write_json(output / "report.json", report)
    return report


def benchmark_escalation(
    study,
    directory: Path,
    *,
    threshold=0.85,
    output_directory=None,
    measurement_path=None,
):
    from dataclasses import asdict

    from src.experiment import ADAPTIVE
    from src.journal_review_revision import (
        carry_unchanged_reviews,
        prepare_review_revision,
    )
    from src.journal_review_study import benchmark_review_study
    from src.journal_runtime import JournalRouting
    from src.journal_scene_review import report_scene_reviews

    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("The routing threshold must be a finite fraction.")
    expert = directory / "journal_escalation"
    measurement = measurement_path or expert / "development" / "report.json"
    report = read_json(measurement)
    model = expert / "large_model"
    if (
        _digest(model / "network.pt") != report["large_weights_sha256"]
        or _digest(expert / "data" / "metadata.json") != report["data_metadata_sha256"]
    ):
        raise ValueError("The measured escalation model or development data changed.")
    source = directory / "journal_review50_adaptive"
    target = output_directory or directory / "journal_review50_adaptive"
    frozen = prepare_review_revision(source, target)
    profile = read_json(target / "runtime" / "profile.json")
    if (
        _digest(Path(profile["small"]["directory"]) / "network.pt")
        != report["small_weights_sha256"]
    ):
        raise ValueError("The measured small model changed.")
    profile["policy"] = ADAPTIVE
    profile["large_backend"] = "grounded"
    profile["large"] = {
        "directory": str(model.resolve()),
        "fact_guidance": True,
        "relative_order": False,
    }
    profile["routing"] = asdict(
        JournalRouting(
            score_source="fact_confidence",
            small_fact_threshold=threshold,
            large_budget_ns=report["large_budget_ns"],
            fallback_to_small=True,
        )
    )
    profile["meaning"] = (
        "Two trained Transformers journal models receive identical predicted objects and original image features. Low small model fact confidence triggers the larger expert when its measured budget fits. INT8 linear layers, two decoder layers and shared image features reduce escalation cost. Insufficient budget preserves the small candidate with an explicit fallback reason. The original larger VLM experiments remain preserved. This is a development candidate without calibrated factual acceptance."
    )
    write_json(target / "runtime" / "profile.json", profile)
    frozen.update(
        profile_sha256=_digest(target / "runtime" / "profile.json"),
        additional_artifacts=[
            {"path": str(path.resolve()), "sha256": _digest(path)}
            for path in (
                model / "network.pt",
                model / "model.json",
                expert / "data" / "metadata.json",
                measurement,
            )
        ],
    )
    write_json(target / "frozen.json", frozen)
    summary = benchmark_review_study(study, directory, review_directory=target)
    carry_unchanged_reviews(source, target)
    report_scene_reviews(target)
    return summary
