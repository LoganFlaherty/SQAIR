"""Run one selected observation at a time in a warm process."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from threading import Condition, Event, Thread
from time import perf_counter_ns
from typing import Literal

_SECOND_NS = 1_000_000_000
DEADLINE_NS = _SECOND_NS
_Status = Literal["pending", "completed", "timed_out", "busy", "failed"]


def validate_deadline_ns(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(
            "The observation deadline must be a positive integer number of nanoseconds."
        )
    return value


@dataclass(frozen=True)
class DeadlineResult:
    status: _Status
    request_id: int
    elapsed_ns: int
    value: object = None
    error: str | None = None


@dataclass
class _Request:
    request_id: int
    started_ns: int
    deadline_ns: int
    payload: object
    response: tuple[object, str | None] | None = None
    expired: bool = False


def _run_process(
    connection: Connection,
    processor: Callable[[object], object],
    initializer: Callable[[], object] | None,
) -> None:
    with connection:
        try:
            try:
                connection.send((initializer() if initializer else None, None))
            except Exception as error:  # noqa: BLE001
                connection.send((None, repr(error)))
                return
            while (message := connection.recv()) is not None:
                request_id, payload = message
                try:
                    connection.send((request_id, processor(payload), None))
                except Exception as error:  # noqa: BLE001
                    connection.send((request_id, None, repr(error)))
        except (EOFError, OSError):
            return


class DeadlineWorker:
    """Keep one process warm with nonblocking submission and polling."""

    def __init__(
        self,
        processor: Callable[[object], object],
        *,
        initializer: Callable[[], object] | None = None,
    ) -> None:
        self._processor = processor
        self._initializer = initializer
        self._condition = Condition()
        self._ready = Event()
        self._closed = False
        self._error: str | None = None
        self._ready_value: object = None
        self._active: _Request | None = None
        self._next_id = 0
        self._process: multiprocessing.Process | None = None
        self._thread: Thread | None = None
        self._connection: Connection | None = None

    def start(self, *, timeout_s: float = 60.0) -> object:
        """Start and warm the child, then return the initializer value."""
        if timeout_s <= 0:
            raise ValueError("The startup timeout must be positive.")
        if self._process is not None or self._closed:
            raise RuntimeError("A deadline worker can be started only once.")
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_run_process,
            args=(child, self._processor, self._initializer),
            daemon=True,
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._process = process
        self._connection = parent
        self._thread = Thread(target=self._relay, args=(parent,), daemon=True)
        try:
            self._thread.start()
            if not self._ready.wait(timeout_s):
                raise TimeoutError("The deadline worker did not finish warming up.")
            if self._error is not None:
                raise RuntimeError(f"Deadline worker startup failed. {self._error}")
        except BaseException:
            self.close(graceful_timeout_s=0)
            raise
        return self._ready_value

    def enqueue(
        self,
        payload: object,
        *,
        started_ns: int | None = None,
        deadline_ns: int = _SECOND_NS,
    ) -> DeadlineResult:
        """Reserve the worker for a selected observation if capacity remains."""
        now = perf_counter_ns()
        deadline_ns = validate_deadline_ns(deadline_ns)
        started_ns = now if started_ns is None else started_ns
        if started_ns > now or deadline_ns <= 0:
            raise ValueError("The start must have passed and the duration be positive.")
        with self._condition:
            request_id = self._next_id
            self._next_id += 1
            elapsed_ns = perf_counter_ns() - started_ns
            if elapsed_ns >= deadline_ns:
                return DeadlineResult("timed_out", request_id, elapsed_ns)
            if self._closed or not self._ready.is_set() or self._error is not None:
                return DeadlineResult(
                    "failed",
                    request_id,
                    elapsed_ns,
                    error=self._error or "Worker not ready.",
                )
            if self._active is not None:
                return DeadlineResult("busy", request_id, elapsed_ns)
            self._active = _Request(request_id, started_ns, deadline_ns, payload)
            self._condition.notify()
            return DeadlineResult("pending", request_id, elapsed_ns)

    def poll(self, request_id: int) -> DeadlineResult:
        """Read a submitted observation once it completes or reaches its deadline."""
        with self._condition:
            request = self._active
            if request is None or request.request_id != request_id or request.expired:
                return DeadlineResult("failed", request_id, 0, error="Unknown request.")
            elapsed_ns = perf_counter_ns() - request.started_ns
            if elapsed_ns >= request.deadline_ns:
                request.expired = True
                if request.response is not None or self._error is not None:
                    self._release()
                return DeadlineResult("timed_out", request_id, elapsed_ns)
            if request.response is not None:
                value, error = request.response
                self._release()
                return DeadlineResult(
                    "completed" if error is None else "failed",
                    request_id,
                    elapsed_ns,
                    value,
                    error,
                )
            if self._closed or self._error is not None:
                self._release()
                return DeadlineResult(
                    "failed",
                    request_id,
                    elapsed_ns,
                    error=self._error or "Worker closed.",
                )
            return DeadlineResult("pending", request_id, elapsed_ns)

    def _release(self) -> None:
        self._active = None
        self._condition.notify_all()

    def wait_until_idle(self, *, timeout_s: float = 30.0) -> None:
        """Wait between offline observations without changing their measured deadline."""
        if timeout_s <= 0:
            raise ValueError("The idle wait timeout must be positive.")
        with self._condition:
            ready = self._condition.wait_for(
                lambda: self._active is None or self._error is not None or self._closed,
                timeout_s,
            )
            if not ready:
                raise TimeoutError("The prior observation did not release the worker.")
            if self._error is not None or self._closed:
                raise RuntimeError(self._error or "The journal worker is closed.")

    def _relay(self, connection: Connection) -> None:
        try:
            self._ready_value, self._error = connection.recv()
            self._ready.set()
            if self._error is not None:
                return
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: (
                            self._closed
                            or (
                                self._active is not None
                                and self._active.response is None
                            )
                        )
                    )
                    request = None if self._closed else self._active
                    if request is not None and request.expired:
                        self._release()
                        continue
                if request is None:
                    connection.send(None)
                    return
                connection.send((request.request_id, request.payload))
                response_id, value, error = connection.recv()
                if response_id != request.request_id:
                    raise RuntimeError(
                        "A worker response identified a different request."
                    )
                with self._condition:
                    if request.expired and self._active is request:
                        self._release()
                    else:
                        request.response = (value, error)
        except Exception as error:  # noqa: BLE001
            with self._condition:
                self._error = repr(error)
            self._ready.set()

    def close(self, *, graceful_timeout_s: float = 1.0) -> None:
        """Close the process and terminate work that exceeds the shutdown allowance."""
        if graceful_timeout_s < 0:
            raise ValueError("The shutdown allowance must be nonnegative.")
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        if self._process is not None:
            self._process.join(graceful_timeout_s)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(1.0)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(1.0)
            if not self._process.is_alive():
                self._process.close()
        if self._connection is not None:
            self._connection.close()
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(1.0)
