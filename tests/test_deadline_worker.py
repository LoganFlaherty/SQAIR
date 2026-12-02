import os
from time import perf_counter, perf_counter_ns, sleep

from src.deadline_worker import DeadlineWorker


def _work(payload):
    value, delay_s = payload
    sleep(delay_s)
    if value == "fail":
        raise ValueError("Unable to process observation.")
    return {"worker_pid": os.getpid(), "value": value}


def _terminal_result(worker, request_id):
    while (result := worker.poll(request_id)).status == "pending":
        sleep(0.005)
    return result


def test_worker_counts_queue_time_and_discards_late_results():
    worker = DeadlineWorker(_work)
    try:
        worker.start()
        stale = worker.enqueue(
            ("skip", 0), started_ns=perf_counter_ns() - 50_000_000, deadline_ns=1
        )
        assert stale.status == "timed_out"
        late = worker.enqueue(("late", 0.5), deadline_ns=100_000_000)
        assert late.status == "pending"
        busy = worker.enqueue(("busy", 0))
        assert busy.status == "busy"
        assert stale.request_id < late.request_id < busy.request_id
        dropped = _terminal_result(worker, late.request_id)
        assert dropped.status == "timed_out"
        assert dropped.elapsed_ns >= 100_000_000
        assert dropped.value is None
        assert worker.enqueue(("still busy", 0)).status == "busy"

        end = perf_counter() + 2.0
        while (fresh := worker.enqueue(("fresh", 0))).status == "busy":
            assert perf_counter() < end
            sleep(0.005)
        assert fresh.status == "pending"
        result = _terminal_result(worker, fresh.request_id)
        assert result.status == "completed"
        assert result.value["value"] == "fresh"
    finally:
        worker.close()
