from types import SimpleNamespace

import numpy as np
import pytest

from src import evaluate, video
from src.journal_data import TASK_ID


def _candidate():
    return {
        "pipeline_task_id": TASK_ID,
        "small": {"caption": "Cars on a street."},
        "decision": {
            "status": "candidate",
            "final_caption": "Cars on a street.",
            "selected_model": "small",
            "route_reasons": (),
        },
    }


@pytest.mark.parametrize(
    ("work_ns", "accepted", "busy", "misses", "fps", "frames", "indexes"),
    [
        (50_000_000, 4, 0, 0, 10, 4, [0, 1, 2, 3]),
        (2_000_000_000, 0, 3, 1, 10, 4, [0, 1, 2, 3]),
        (50_000_000, 5, 0, 0, 30, 13, [0, 3, 6, 9, 12]),
    ],
)
def test_footage_keeps_reading_while_worker_is_busy(
    tmp_path,
    monkeypatch,
    work_ns,
    accepted,
    busy,
    misses,
    fps,
    frames,
    indexes,
):
    now = [10_000_000_000]

    def sleep(seconds):
        now[0] += max(1, int(seconds * 1e9))

    class Capture:
        def __init__(self, source):
            self.frames = 0
            self.closed = False

        def isOpened(self):
            return True

        def get(self, property_id):
            return fps

        def read(self):
            now[0] += 2_000_000
            self.frames += 1
            return (
                (
                    True,
                    np.full((8, 16, 3), (self.frames, 20, 30), dtype=np.uint8),
                )
                if self.frames <= frames
                else (False, None)
            )

        def release(self):
            self.closed = True

    class Worker:
        def __init__(self, processor, *, initializer):
            self.next_id = 0
            self.pending = None

        def start(self):
            return {"test_fixture": True}

        def enqueue(self, payload, *, started_ns, deadline_ns):
            self.next_id += 1
            if self.pending:
                return SimpleNamespace(
                    request_id=self.next_id, status="busy", error=None
                )
            self.pending = (self.next_id, started_ns, deadline_ns)
            return SimpleNamespace(request_id=self.next_id, status="pending")

        def poll(self, request_id):
            _, started, deadline = self.pending
            elapsed = now[0] - started
            if elapsed >= deadline:
                return SimpleNamespace(request_id=request_id, status="timed_out")
            if elapsed >= work_ns:
                self.pending = None
                return SimpleNamespace(
                    request_id=request_id,
                    status="completed",
                    value=_candidate(),
                )
            return SimpleNamespace(request_id=request_id, status="pending")

        def close(self):
            pass

    monkeypatch.setattr(video, "DeadlineWorker", Worker)
    monkeypatch.setattr(video.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(video, "perf_counter_ns", lambda: now[0])
    monkeypatch.setattr(video, "sleep", sleep)
    source = tmp_path / "footage.mp4"
    source.write_bytes(b"fixture")
    artifact = tmp_path / "calibration.json"
    artifact.write_text("{}", encoding="utf-8")
    output = tmp_path / "output"
    summary = video.caption_video(
        source,
        output,
        interval_s=0.1,
        journal_profile=artifact,
    )
    expected = {
        "selected_observations": len(indexes),
        "accepted_captions": 0,
        "candidate_captions": accepted,
        "deadline_seconds": 1.0,
        "deadline_misses": misses,
        "busy_observations": busy,
    }
    assert summary == expected
    journal = evaluate.read_jsonl(output / "journal.jsonl")
    assert [row["frame_index"] for row in journal] == indexes
    assert all(
        row["final_caption"] is None for row in journal if row["status"] != "candidate"
    )
    assert all(
        row["timings_ns"]["total"] < 1e9
        for row in journal
        if row["status"] == "candidate"
    )
    for row in journal:
        path = output / row["frame_path"]
        pixels = video.cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        assert tuple(pixels[0, 0]) == (row["frame_index"] + 1, 20, 30)
        assert row["frame_path"] in (output / "journal.html").read_text(
            encoding="utf-8"
        )
    assert len(list((output / "frames").glob("*.png"))) == len(indexes)


def test_payload_flush_crossing_deadline_cannot_count_as_a_timely_caption(
    monkeypatch, tmp_path
):
    clock = iter([999_999_990, 999_999_995, 1_000_000_001])
    monkeypatch.setattr(video, "perf_counter_ns", lambda: next(clock))
    response = SimpleNamespace(
        status="completed",
        request_id=1,
        value=_candidate(),
    )
    with (tmp_path / "entry.jsonl").open("w", encoding="utf-8") as stream:
        metadata = {"started_ns": 0}
        record = video._finish_observation(metadata, response, stream)
    assert record["deadline_missed"]
    assert record["final_caption"] is None
    assert record["route_reasons"] == ("deadline_missed",)
    staged = evaluate.read_jsonl(tmp_path / "entry.jsonl")[0]
    assert staged["entry_kind"] == "provisional_caption_attempt"
    assert "status" not in staged and "final_caption" not in staged


def test_frame_storage_crossing_deadline_discards_completed_caption(
    monkeypatch, tmp_path
):
    from io import StringIO

    from src import journal_export

    now = [900_000_000]

    def encode(*args, **kwargs):
        now[0] += 200_000_000
        return True, np.array([1, 2, 3], dtype=np.uint8)

    monkeypatch.setattr(journal_export.cv2, "imencode", encode)
    monkeypatch.setattr(video, "perf_counter_ns", lambda: now[0])
    metadata = {"started_ns": 0}
    metadata["frame_path"] = video.save_journal_frame(
        tmp_path, np.zeros((8, 16, 3), dtype=np.uint8), 0
    )
    response = SimpleNamespace(
        status="completed",
        request_id=1,
        value=_candidate(),
    )
    record = video._finish_observation(metadata, response, StringIO())
    assert record["deadline_missed"]
    assert record["final_caption"] is None
    assert record["route_reasons"] == ("deadline_missed",)
    assert (tmp_path / record["frame_path"]).is_file()
