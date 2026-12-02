"""Evaluate the same multimodal journal pipeline used for footage processing."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter_ns, sleep

from src.deadline_worker import DEADLINE_NS, DeadlineWorker, validate_deadline_ns
from src.dtld_adapter import decode_observation
from src.experiment import write_json, write_jsonl
from src.journal_data import TASK_ID
from src.journal_export import save_journal_frame, write_journal_views
from src.journal_runtime import initialize_journal_worker, journal_worker


def prepare_single_profile(
    directory: Path,
    *,
    model_directory: Path | None = None,
    output_directory: Path | None = None,
    detector_memory_format: str = "channels_last",
    deadline_seconds: float = DEADLINE_NS / 1e9,
) -> dict:
    from dataclasses import asdict

    from src.experiment import SMALL_ONLY, read_json
    from src.journal_grounding import VERSION as GROUNDED_VERSION
    from src.journal_runtime import JournalRouting

    if detector_memory_format not in {"contiguous", "channels_last"}:
        raise ValueError("Choose a supported detector tensor memory format.")
    import math

    if (
        type(deadline_seconds) not in (int, float)
        or not math.isfinite(deadline_seconds)
        or not math.isfinite(deadline_seconds * 1e9)
    ):
        raise ValueError("The observation deadline must be a finite number of seconds.")
    deadline_ns = validate_deadline_ns(round(deadline_seconds * 1e9))
    if deadline_ns <= JournalRouting().write_reserve_ns:
        raise ValueError(
            "The observation deadline must leave time beyond the journal writing reserve."
        )
    model = model_directory or directory / "journal_review50" / "model"
    active_profile = directory / "journal_single" / "runtime" / "profile.json"
    active = {}
    if model_directory is None and active_profile.is_file():
        active = read_json(active_profile)
        if active.get("small_backend") == "grounded":
            model = Path(active["small"]["directory"])
    trained = read_json(model / "model.json")
    if (
        trained.get("task_id") != TASK_ID
        or trained.get("completed_steps", 0) < 1
        or trained.get("feature_version") != GROUNDED_VERSION
    ):
        raise ValueError("Use a trained grounded journal model.")
    target = output_directory or directory / "journal_single" / "runtime"
    if target.exists():
        raise ValueError("Use a new single model runtime profile directory.")
    dataset = read_json(directory / "journal_training" / "metadata.json")
    profile = {
        "schema": 1,
        "task_id": TASK_ID,
        "policy": SMALL_ONLY,
        "small_backend": "grounded",
        "deadline_ns": deadline_ns,
        "quality_size": [512, 256],
        "image_memory_format": "channels_last",
        "detector_memory_format": detector_memory_format,
        "small": {
            "directory": str(model.resolve()),
            "fact_guidance": True,
            "relative_order": False,
        },
        "large_backend": "grounded",
        "large": {
            "directory": str(
                (directory / "journal_escalation" / "large_model").resolve()
            ),
            "fact_guidance": True,
            "relative_order": False,
        },
        "detector_directory": str(
            (directory / "detector" / "selected_model").resolve()
        ),
        "color_directory": str((directory / "color_calibrated").resolve()),
        "geometry_filter": dataset["geometry_filter"],
        "routing": asdict(JournalRouting()),
        "quality_gate": {},
        "quality_reviewed": False,
        "normalization": {"a": 0, "b": 0},
        "meaning": "One trained neural journal generator receives original image features and filtered detector geometry. The larger grounded expert is not loaded under the small only policy. Captions remain factual validation candidates. Complete entries must finish within the declared observation deadline.",
    }
    if active:
        profile["geometry_filter"] = active.get(
            "geometry_filter", profile["geometry_filter"]
        )
        if active.get("signal_recovery") is not None:
            profile["signal_recovery"] = active["signal_recovery"]
    write_json(target / "profile.json", profile)
    return profile


def benchmark_journals(
    study,
    directory: Path,
    *,
    profile_path: Path,
    output_directory: Path,
    split="validation",
    max_frames=None,
    policy=None,
) -> dict:
    from src.focused_workflow import _prepared

    if split not in {"validation", "pilot"}:
        raise ValueError(
            "Use development or pilot observations before a journal profile is frozen."
        )
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("The observation limit must be positive.")
    if output_directory.exists():
        raise ValueError("Use a new output directory for each fresh journal benchmark.")
    manifest, _ = _prepared(study, directory)
    rows = [row for row in manifest if row["split"] == split]
    rows = rows[:max_frames] if max_frames else rows
    if not rows:
        raise ValueError("No observations were selected for journal benchmarking.")
    observations = study._inventory()
    return benchmark_observations(
        observations,
        rows,
        profile_path=profile_path,
        output_directory=output_directory,
        policy=policy,
    )


def benchmark_observations(
    observations,
    rows: list[dict],
    *,
    profile_path: Path,
    output_directory: Path,
    policy=None,
) -> dict:
    """Run a declared observation partition through the shared footage worker."""
    from src.focused_workflow import _digest
    from src.video import _finish_observation

    if not rows or output_directory.exists():
        raise ValueError("Use nonempty observations and a new benchmark directory.")
    worker = DeadlineWorker(
        journal_worker,
        initializer=partial(initialize_journal_worker, profile_path.resolve(), policy),
    )
    records = []
    try:
        runtime = worker.start()
        deadline_ns = validate_deadline_ns(runtime.get("deadline_ns", DEADLINE_NS))
        output_directory.mkdir(parents=True)
        with (output_directory / "entries.partial.jsonl").open(
            "w", encoding="utf-8"
        ) as stream:
            for index, source in enumerate(rows):
                worker.wait_until_idle()
                started = perf_counter_ns()
                frame = decode_observation(observations[source["observation_id"]])
                metadata = {
                    key: source[key]
                    for key in (
                        "observation_id",
                        "sequence_id",
                        "timestamp_raw",
                        "split",
                    )
                }
                metadata.update(
                    started_ns=started,
                    annotation_mode="learned_journal",
                    deadline_ns=deadline_ns,
                    input_size=[frame.shape[1], frame.shape[0]],
                    input_pixel_hash=source["input_pixel_hash"],
                )
                response = worker.enqueue(
                    {"frame": frame, "started_ns": started},
                    started_ns=started,
                    deadline_ns=deadline_ns,
                )
                metadata["frame_path"] = save_journal_frame(
                    output_directory, frame, index
                )
                while response.status == "pending":
                    sleep(0.001)
                    response = worker.poll(response.request_id)
                if (
                    response.status == "completed"
                    and response.value["input_pixel_hash"] != source["input_pixel_hash"]
                ):
                    raise ValueError(
                        "A journal benchmark observation changed its pixels."
                    )
                record = _finish_observation(metadata, response, stream)
                records.append(record)
                print(
                    f"{source['observation_id'][:12]} {record['status']}. {record['timings_ns']['total'] / 1e6:.1f} ms.",
                    flush=True,
                )
        write_jsonl(output_directory / "journal.jsonl", records)
        write_journal_views(output_directory, records, quality_profile=runtime)
        summary = {
            "deadline_seconds": deadline_ns / 1e9,
            "observations": len(records),
            "candidate_captions": sum(row["status"] == "candidate" for row in records),
            "deadline_misses": sum(row["deadline_missed"] for row in records),
            "escalations": sum("escalated" in row["route_reasons"] for row in records),
        }
        import numpy as np

        elapsed = np.array([row["timings_ns"]["total"] / 1e6 for row in records])
        summary["latency"] = {
            "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "maximum_ms": float(elapsed.max()),
        }
        summary["candidate_coverage"] = summary["candidate_captions"] / len(records)
        write_json(
            output_directory / "metadata.json",
            {
                "pipeline": runtime,
                "profile_sha256": _digest(profile_path),
                "summary": summary,
                "meaning": "Fresh image inference and language generation through the same worker and final publication decision as footage. Timing includes decode, lossless frame storage and payload writing. Frame paths are relative to the journal directory. Readable text and HTML views are materialized after the run. Automatic training targets do not establish factual accuracy.",
            },
        )
        return summary
    finally:
        worker.close()
