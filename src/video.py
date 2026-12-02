"""Sample footage while a persistent CPU worker produces bounded caption work."""

from __future__ import annotations

import math
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter_ns, sleep

import cv2

from src.deadline_worker import DEADLINE_NS, DeadlineWorker, validate_deadline_ns
from src.experiment import Decision, _json_line, write_json, write_jsonl
from src.journal_export import save_journal_frame, write_journal_views


def _finish_observation(metadata: dict, response, stream) -> dict:
    deadline_ns = validate_deadline_ns(metadata.get("deadline_ns", DEADLINE_NS))
    record = {**metadata, "request_id": response.request_id, "small": None}
    if response.status == "completed":
        record.update(response.value)
        elapsed = perf_counter_ns() - metadata["started_ns"]
        from src.journal_data import TASK_ID

        if record.get("pipeline_task_id") != TASK_ID:
            raise ValueError("The shared journal pipeline returned a different task.")
        if record.get("pipeline_deadline_ns", deadline_ns) != deadline_ns:
            raise ValueError("The worker and publication deadlines must match.")
        decision = Decision(**record.pop("decision"))
        if elapsed >= deadline_ns:
            decision = Decision("abstained", None, None, ("deadline_missed",))
    elif response.status == "timed_out":
        decision = Decision("abstained", None, None, ("deadline_missed",))
    elif response.status == "busy":
        decision = Decision("abstained", None, None, ("worker_busy",))
    else:
        decision = Decision("failed", None, None, ("worker_failed",))
        record["error"] = response.error
    record.update(asdict(decision))
    provisional = {
        key: value
        for key, value in record.items()
        if key not in {"status", "final_caption", "selected_model", "route_reasons"}
    }
    provisional["entry_kind"] = "provisional_caption_attempt"
    writing = perf_counter_ns()
    stream.write(_json_line(provisional))
    stream.flush()
    written = perf_counter_ns()
    total = written - metadata["started_ns"]
    record.update(
        timings_ns={"total": total, "write": written - writing},
        deadline_ns=deadline_ns,
        deadline_missed=total >= deadline_ns,
    )
    if record["deadline_missed"] and decision.final_caption is not None:
        record.update(asdict(Decision("abstained", None, None, ("deadline_missed",))))
    return record


def caption_video(
    source: Path,
    output: Path,
    *,
    interval_s: float = 2.0,
    journal_profile: Path,
) -> dict:
    """Process selected observations at playback pace and discard stale results."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("The observation interval must be finite and positive.")
    interval_ns_float = interval_s * 1e9
    if not math.isfinite(interval_ns_float) or interval_ns_float < 1:
        raise ValueError(
            "The observation interval must fit a positive nanosecond duration."
        )
    interval_ns = round(interval_ns_float)
    if not source.is_file() or not journal_profile.is_file():
        raise ValueError("Provide an existing footage file and journal profile.")
    if output.exists():
        raise ValueError("Use a new output directory for each footage run.")
    source = source.resolve()
    from src.journal_runtime import initialize_journal_worker, journal_worker

    worker = DeadlineWorker(
        journal_worker,
        initializer=partial(initialize_journal_worker, journal_profile.resolve()),
    )
    capture = None
    records = []
    try:
        runtime = worker.start()
        deadline_ns = validate_deadline_ns(runtime.get("deadline_ns", DEADLINE_NS))
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise ValueError(f"Could not open footage {source}.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Footage must declare a finite positive frame rate.")
        output.mkdir(parents=True)
        started = perf_counter_ns()
        frame_index = 0
        next_observation_ns = 0
        pending = None
        with (output / "entries.partial.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as stream:
            while True:
                if pending is not None:
                    response = worker.poll(pending[0])
                    if response.status != "pending":
                        records.append(
                            _finish_observation(pending[1], response, stream)
                        )
                        pending = None
                frame_time_ns = round(frame_index * 1e9 / fps)
                wait_s = (started + frame_time_ns - perf_counter_ns()) / 1e9
                if wait_s > 0:
                    sleep(min(0.005, wait_s))
                    continue
                selected_started = perf_counter_ns()
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_time_ns >= next_observation_ns:
                    metadata = {
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_time_ns / 1e9,
                        "source": str(source),
                        "started_ns": selected_started,
                    }
                    metadata["annotation_mode"] = "learned_journal"
                    metadata["deadline_ns"] = deadline_ns
                    response = worker.enqueue(
                        {"frame": frame, "started_ns": selected_started},
                        started_ns=selected_started,
                        deadline_ns=deadline_ns,
                    )
                    metadata["frame_path"] = save_journal_frame(
                        output, frame, frame_index
                    )
                    if response.status == "pending":
                        pending = (response.request_id, metadata)
                    else:
                        records.append(_finish_observation(metadata, response, stream))
                    next_observation_ns = (
                        frame_time_ns // interval_ns + 1
                    ) * interval_ns
                frame_index += 1
            while pending is not None:
                response = worker.poll(pending[0])
                if response.status == "pending":
                    sleep(0.005)
                    continue
                records.append(_finish_observation(pending[1], response, stream))
                pending = None
        records.sort(key=lambda row: row["frame_index"])
        write_jsonl(output / "journal.jsonl", records)
        write_journal_views(output, records, quality_profile=runtime)
        summary = {
            "selected_observations": len(records),
            "accepted_captions": sum(row["status"] == "accepted" for row in records),
            "deadline_misses": sum(row["deadline_missed"] for row in records),
            "busy_observations": sum(
                "worker_busy" in row["route_reasons"] for row in records
            ),
        }
        summary["deadline_seconds"] = deadline_ns / 1e9
        summary["candidate_captions"] = sum(
            row["status"] == "candidate" for row in records
        )
        write_json(
            output / "metadata.json",
            {
                "model": runtime,
                "fps": fps,
                "timestamp_basis": "Frame index divided by declared frame rate. Variable frame rate source timestamps are not recovered.",
                "interval_s": interval_s,
                "summary": summary,
                "meaning": "Paced footage replay with blocking source and journal I/O. One worker request may be in flight. Busy observations abstain. Late results are discarded. Timings include frame decode, lossless frame storage, IPC, processing, parent scheduling and provisional caption payload flush. Frame paths are relative to the journal directory. The provisional file has no accepted caption decisions. Canonical journal decisions, timing fields and readable views are materialized after the run. Windows scheduling and storage can still miss the deadline. A miss is not a completed timely caption. This is not a guaranteed live caption output stream.",
            },
        )
        return summary
    finally:
        if capture is not None:
            capture.release()
        worker.close()
