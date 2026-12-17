"""Supervise one persistent spawn worker generation with hard deadlines."""

from __future__ import annotations

import math
import multiprocessing
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from legal_scraper.research_agent.contracts import AgentResult
from legal_scraper.research_agent.worker import (
    MAX_FRAME_BYTES,
    FailurePacket,
    FrameTooLargeError,
    ProgressPacket,
    ProtocolError,
    ReadyPacket,
    ResultPacket,
    ShutdownCommand,
    WorkerJob,
    WorkerReply,
    _is_json_safe,
    decode_worker_packet,
    encode_packet,
    worker_main,
)

StateName = Literal[
    "starting",
    "ready",
    "busy",
    "recovering",
    "degraded",
    "closing",
    "closed",
]

DEFAULT_STARTUP_TIMEOUT_SECONDS = 180.0
DEFAULT_BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 2.0
DEFAULT_TERMINATE_GRACE_SECONDS = 2.0
DEFAULT_KILL_GRACE_SECONDS = 2.0
_WAIT_SLICE_SECONDS = 0.05
_IO_POLL_SECONDS = 0.01
_CONFIG_FATAL_JOB_CODES = frozenset({"unauthorized", "forbidden"})


@dataclass
class _ActiveJob:
    job: WorkerJob
    deadline: float
    generation: int
    wait_started: float = field(default_factory=time.monotonic)
    progress: dict[str, Any] | None = None
    reply: WorkerReply | None = None


@dataclass
class _WorkerHandle:
    generation: int
    process: Any
    conn: Any
    inbound: queue.Queue[tuple[str, Any]] = field(default_factory=queue.Queue)
    outbound: queue.Queue[bytes] = field(default_factory=queue.Queue)
    stop_io: threading.Event = field(default_factory=threading.Event)
    io_thread: threading.Thread | None = None
    io_started: bool = False
    ready: bool = False
    busy: bool = False
    started_at: float = 0.0
    startup_deadline: float = 0.0


def _default_process_factory(
    ctx: Any,
    target: Callable[..., None],
    args: tuple[Any, ...],
    name: str,
) -> Any:
    return ctx.Process(target=target, args=args, name=name, daemon=True)


def _close_connection(conn: Any) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:
        pass


class WorkerSupervisor:
    """Lifecycle manager for one spawn-isolated research worker."""

    def __init__(
        self,
        *,
        startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        backoff_seconds: Sequence[float] = DEFAULT_BACKOFF_SECONDS,
        shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
        terminate_grace_seconds: float = DEFAULT_TERMINATE_GRACE_SECONDS,
        kill_grace_seconds: float = DEFAULT_KILL_GRACE_SECONDS,
        frame_limit_bytes: int = MAX_FRAME_BYTES,
        clock: Callable[[], float] = time.monotonic,
        spawn_target: Callable[..., None] | None = None,
        spawn_args: tuple[Any, ...] = (),
        process_factory: Callable[..., Any] | None = None,
        context: Any | None = None,
    ) -> None:
        self._validate_positive_seconds(
            "startup_timeout_seconds", startup_timeout_seconds
        )
        self._validate_nonnegative_seconds(
            "shutdown_timeout_seconds", shutdown_timeout_seconds
        )
        self._validate_nonnegative_seconds(
            "terminate_grace_seconds", terminate_grace_seconds
        )
        self._validate_nonnegative_seconds("kill_grace_seconds", kill_grace_seconds)
        if not backoff_seconds:
            raise ValueError("backoff_seconds must not be empty")
        normalized_backoff: list[float] = []
        for delay in backoff_seconds:
            if (
                isinstance(delay, bool)
                or not isinstance(delay, (int, float))
                or not math.isfinite(float(delay))
                or delay <= 0
            ):
                raise ValueError("backoff_seconds must contain positive finite numbers")
            normalized_backoff.append(float(delay))
        if (
            isinstance(frame_limit_bytes, bool)
            or not isinstance(frame_limit_bytes, int)
            or frame_limit_bytes < 1
        ):
            raise ValueError("frame_limit_bytes must be a positive integer")
        if not callable(clock):
            raise ValueError("clock must be callable")
        if spawn_target is not None and not callable(spawn_target):
            raise ValueError("spawn_target must be callable")
        if not isinstance(spawn_args, tuple):
            raise ValueError("spawn_args must be a tuple")
        if process_factory is not None and not callable(process_factory):
            raise ValueError("process_factory must be callable")

        self._startup_timeout_seconds = float(startup_timeout_seconds)
        self._backoff_seconds = tuple(normalized_backoff)
        self._shutdown_timeout_seconds = float(shutdown_timeout_seconds)
        self._terminate_grace_seconds = float(terminate_grace_seconds)
        self._kill_grace_seconds = float(kill_grace_seconds)
        self._frame_limit_bytes = frame_limit_bytes
        self._clock = clock
        self._spawn_target = spawn_target if spawn_target is not None else worker_main
        self._spawn_args = spawn_args
        self._process_factory = process_factory or _default_process_factory
        self._context = (
            context if context is not None else multiprocessing.get_context("spawn")
        )

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._state: StateName = "closed"
        self._started = False
        self._closed_permanently = False
        self._closing_requested = False
        self._manager_stop = False
        self._manager_thread: threading.Thread | None = None

        self._generation = 0
        self._worker: _WorkerHandle | None = None
        self._retiring_worker: _WorkerHandle | None = None
        self._retirement_context: dict[str, Any] | None = None
        self._active: _ActiveJob | None = None

        self._startup_failures = 0
        self._next_retry_at: float | None = None
        self._ever_ready = False
        self._fatal_error = False
        self._last_error_code: str | None = None
        self._last_error_detail: str | None = None
        self._last_progress: dict[str, Any] | None = None
        self._recovery_requested = False
        self._recovery_context: dict[str, Any] | None = None
        self._shutdown_had_active = False

    @staticmethod
    def _validate_positive_seconds(name: str, value: object) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive finite number")

    @staticmethod
    def _validate_nonnegative_seconds(name: str, value: object) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative finite number")

    @property
    def generation(self) -> int:
        with self._cond:
            return self._generation

    @property
    def last_error_code(self) -> str | None:
        with self._cond:
            return self._last_error_code

    @property
    def last_error_detail(self) -> str | None:
        with self._cond:
            return self._last_error_detail

    @property
    def last_progress(self) -> dict[str, Any] | None:
        with self._cond:
            if self._last_progress is None:
                return None
            return dict(self._last_progress)

    def state(self) -> str:
        with self._cond:
            return self._state

    def deadline_after(self, timeout_seconds: float) -> float:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds < 0
        ):
            raise ValueError("timeout_seconds must be a non-negative finite number")
        with self._cond:
            return self._clock() + float(timeout_seconds)

    def start(self) -> None:
        with self._cond:
            if self._closed_permanently or self._closing_requested:
                raise RuntimeError("worker supervisor is closed")
            if self._started:
                return
            self._started = True
            self._state = "starting"
            self._next_retry_at = self._clock()
            self._manager_thread = threading.Thread(
                target=self._manager_loop,
                name="legalqa-worker-supervisor",
                daemon=True,
            )
            self._manager_thread.start()
            self._cond.notify_all()

    def wait_ready(self, timeout_seconds: float) -> bool:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds < 0
        ):
            raise ValueError("timeout_seconds must be a non-negative finite number")
        end = time.monotonic() + float(timeout_seconds)
        with self._cond:
            while True:
                self._cond.notify_all()
                if self._state == "ready":
                    return True
                if self._state in ("closing", "closed") or self._fatal_error:
                    return False
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(remaining, _WAIT_SLICE_SECONDS))

    def _close_wait_seconds(self) -> float:
        return (
            self._shutdown_timeout_seconds
            + self._terminate_grace_seconds
            + self._kill_grace_seconds
            + 0.25
        )

    def close(self) -> None:
        with self._cond:
            if self._state == "closed" and (
                self._manager_thread is None or not self._manager_thread.is_alive()
            ):
                self._closed_permanently = True
                return
            if self._closing_requested:
                deadline = time.monotonic() + self._close_wait_seconds()
                while self._state != "closed":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return
                    self._cond.wait(timeout=min(remaining, _WAIT_SLICE_SECONDS))
                return
            self._closing_requested = True
            self._closed_permanently = True
            self._next_retry_at = None
            if not self._started:
                self._state = "closed"
                self._cond.notify_all()
                return
            if self._active is not None:
                self._shutdown_had_active = True
                active = self._active
                if active.reply is None:
                    active.reply = WorkerReply(
                        generation=active.generation,
                        request_id=active.job.request_id,
                        kind=active.job.kind,
                        status="failure",
                        code="closed",
                        progress=active.progress,
                    )
                self._active = None
            self._state = "closing"
            self._cond.notify_all()
            thread = self._manager_thread
        if thread is not None and thread is not threading.current_thread():
            deadline = time.monotonic() + self._close_wait_seconds()
            remaining = deadline - time.monotonic()
            if remaining > 0:
                thread.join(timeout=remaining)
        with self._cond:
            if thread is None or not thread.is_alive():
                self._state = "closed"
            self._cond.notify_all()

    def execute(self, job: WorkerJob, *, deadline_at: float) -> WorkerReply:
        if not isinstance(job, WorkerJob):
            raise TypeError("job must be a WorkerJob")
        if (
            isinstance(deadline_at, bool)
            or not isinstance(deadline_at, (int, float))
            or not math.isfinite(float(deadline_at))
            or deadline_at <= 0
        ):
            raise ValueError("deadline_at must be a positive finite number")
        effective_deadline = min(float(job.deadline_at), float(deadline_at))
        wire_job = job.model_copy(update={"deadline_at": effective_deadline})
        try:
            encoded = encode_packet(wire_job, max_bytes=self._frame_limit_bytes)
        except FrameTooLargeError:
            return self._failure_reply(job, "frame_too_large")
        except ProtocolError:
            return self._failure_reply(job, "protocol_error")

        with self._cond:
            if self._closing_requested or self._state in ("closing", "closed"):
                return self._failure_reply(job, "closed")
            if job.generation != self._generation:
                return self._failure_reply(job, "stale_generation")
            if self._clock() >= effective_deadline:
                return WorkerReply(
                    generation=job.generation,
                    request_id=job.request_id,
                    kind=job.kind,
                    status="timeout",
                    code="timeout",
                    waited_ms=0,
                )
            if self._state == "busy" or (
                self._state == "ready" and self._active is not None
            ):
                return self._failure_reply(job, "busy")
            if self._state != "ready" or self._worker is None or not self._worker.ready:
                return self._failure_reply(job, "not_ready")
            worker = self._worker
            active = _ActiveJob(
                job=job,
                deadline=effective_deadline,
                generation=worker.generation,
            )
            self._active = active
            self._state = "busy"
            worker.busy = True
            self._last_progress = None
            try:
                worker.outbound.put_nowait(encoded)
            except queue.Full:
                self._active = None
                self._state = "ready"
                self._cond.notify_all()
                return self._failure_reply(job, "not_ready")
            self._cond.notify_all()
            while active.reply is None:
                if self._closing_requested:
                    active.reply = self._failure_reply(job, "closed")
                    if self._active is active:
                        self._active = None
                    self._cond.notify_all()
                    break
                now = self._clock()
                if now >= effective_deadline:
                    self._timeout_active_locked(active)
                    break
                remaining = effective_deadline - now
                if remaining <= 0:
                    self._timeout_active_locked(active)
                    break
                self._cond.wait(timeout=min(remaining, _WAIT_SLICE_SECONDS))
            return active.reply  # type: ignore[return-value]

    def _failure_reply(self, job: WorkerJob, code: str) -> WorkerReply:
        return WorkerReply(
            generation=job.generation,
            request_id=job.request_id,
            kind=job.kind,
            status="failure",
            code=code,
        )

    def _wait_ms_for(self, active: _ActiveJob) -> int:
        return max(0, int(round((time.monotonic() - active.wait_started) * 1000)))

    def _timeout_active_locked(self, active: _ActiveJob) -> None:
        if active.reply is not None:
            return
        active.reply = WorkerReply(
            generation=active.generation,
            request_id=active.job.request_id,
            kind=active.job.kind,
            status="timeout",
            code="timeout",
            progress=(dict(active.progress) if active.progress is not None else None),
            waited_ms=self._wait_ms_for(active),
        )
        if self._active is active:
            self._active = None
        if self._state not in ("closing", "closed"):
            self._state = "recovering"
            self._recovery_requested = True
            self._recovery_context = {
                "cause": "timeout",
                "startup_failure": False,
                "fatal": False,
            }
        self._cond.notify_all()

    def _mark_last_error_locked(self, code: str, detail: str | None) -> None:
        self._last_error_code = code
        self._last_error_detail = detail

    def _start_recovery_locked(
        self,
        cause: str,
        *,
        startup_failure: bool,
        fatal: bool = False,
    ) -> None:
        self._mark_last_error_locked(cause, self._last_error_detail)
        if self._closing_requested or self._state in ("closing", "closed"):
            return
        self._state = "recovering"
        self._recovery_requested = True
        self._recovery_context = {
            "cause": cause,
            "startup_failure": startup_failure,
            "fatal": fatal,
        }
        self._cond.notify_all()

    def _handle_worker_loss_locked(
        self,
        worker: _WorkerHandle,
        code: str,
        *,
        startup: bool,
    ) -> None:
        if worker is not self._worker:
            return
        active = self._active
        if active is not None and active.generation == worker.generation:
            if self._clock() >= active.deadline:
                self._timeout_active_locked(active)
                return
            active.reply = WorkerReply(
                generation=active.generation,
                request_id=active.job.request_id,
                kind=active.job.kind,
                status="failure",
                code=code,
            )
            if self._active is active:
                self._active = None
        self._start_recovery_locked(code, startup_failure=startup)

    def _handle_inbound_locked(
        self, worker: _WorkerHandle, event: tuple[str, Any]
    ) -> None:
        if worker is not self._worker:
            return
        kind, payload = event
        if kind == "closed" or kind == "io_error":
            self._handle_worker_loss_locked(
                worker, "worker_crashed", startup=not worker.ready
            )
            return
        if kind == "frame_error":
            self._handle_worker_loss_locked(
                worker, "protocol_error", startup=not worker.ready
            )
            return
        if kind != "frame":
            return
        data = payload[0]
        try:
            packet = decode_worker_packet(data, max_bytes=self._frame_limit_bytes)
        except (ProtocolError, FrameTooLargeError):
            self._handle_worker_loss_locked(
                worker, "protocol_error", startup=not worker.ready
            )
            return
        if packet.generation != worker.generation:
            return
        if isinstance(packet, ReadyPacket):
            if worker.ready or self._active is not None:
                self._handle_worker_loss_locked(
                    worker, "protocol_error", startup=not worker.ready
                )
                return
            worker.ready = True
            self._startup_failures = 0
            self._ever_ready = True
            self._last_error_code = None
            self._last_error_detail = None
            if self._state not in ("closing", "closed"):
                self._state = "ready"
            self._cond.notify_all()
            return
        if isinstance(packet, ProgressPacket):
            active = self._active
            if (
                active is None
                or active.generation != worker.generation
                or packet.request_id != active.job.request_id
            ):
                return
            if self._clock() >= active.deadline:
                return
            active.progress = packet.event
            self._last_progress = packet.event
            self._cond.notify_all()
            return
        if isinstance(packet, ResultPacket):
            active = self._active
            if (
                active is None
                or active.generation != worker.generation
                or packet.request_id != active.job.request_id
            ):
                return
            if self._clock() >= active.deadline:
                self._timeout_active_locked(active)
                return
            if not self._validate_result(active.job.kind, packet.result):
                active.reply = WorkerReply(
                    generation=active.generation,
                    request_id=active.job.request_id,
                    kind=active.job.kind,
                    status="failure",
                    code="protocol_error",
                )
                if self._active is active:
                    self._active = None
                self._start_recovery_locked("protocol_error", startup_failure=False)
                return
            if self._clock() >= active.deadline:
                self._timeout_active_locked(active)
                return
            active.reply = WorkerReply(
                generation=active.generation,
                request_id=active.job.request_id,
                kind=active.job.kind,
                status="result",
                result=packet.result,
            )
            worker.busy = False
            if self._active is active:
                self._active = None
            if self._state not in ("closing", "closed"):
                self._state = "ready"
            self._cond.notify_all()
            return
        if isinstance(packet, FailurePacket):
            if packet.stage == "startup":
                if worker.ready:
                    self._handle_worker_loss_locked(
                        worker, "protocol_error", startup=False
                    )
                    return
                self._mark_last_error_locked(packet.code, packet.detail)
                if packet.fatal:
                    self._fatal_error = True
                    self._start_recovery_locked(
                        packet.code, startup_failure=False, fatal=True
                    )
                else:
                    self._start_recovery_locked(packet.code, startup_failure=True)
                return
            active = self._active
            if (
                active is None
                or active.generation != worker.generation
                or packet.request_id != active.job.request_id
            ):
                return
            if self._clock() >= active.deadline:
                self._timeout_active_locked(active)
                return
            if packet.code in _CONFIG_FATAL_JOB_CODES:
                active.reply = WorkerReply(
                    generation=active.generation,
                    request_id=active.job.request_id,
                    kind=active.job.kind,
                    status="failure",
                    code=packet.code,
                    progress=(
                        dict(active.progress) if active.progress is not None else None
                    ),
                    waited_ms=self._wait_ms_for(active),
                )
                if self._active is active:
                    self._active = None
                self._fatal_error = True
                self._mark_last_error_locked(packet.code, packet.detail)
                self._start_recovery_locked(
                    packet.code, startup_failure=False, fatal=True
                )
                return
            if packet.fatal or packet.code == "timeout":
                status: Literal["timeout", "failure"] = (
                    "timeout" if packet.code == "timeout" else "failure"
                )
                active.reply = WorkerReply(
                    generation=active.generation,
                    request_id=active.job.request_id,
                    kind=active.job.kind,
                    status=status,
                    code=packet.code,
                    progress=(
                        dict(active.progress) if active.progress is not None else None
                    ),
                    waited_ms=self._wait_ms_for(active),
                )
                if self._active is active:
                    self._active = None
                if self._state not in ("closing", "closed"):
                    self._state = "recovering"
                    self._recovery_requested = True
                    self._recovery_context = {
                        "cause": packet.code,
                        "startup_failure": False,
                        "fatal": False,
                    }
                self._cond.notify_all()
                return
            active.reply = WorkerReply(
                generation=active.generation,
                request_id=active.job.request_id,
                kind=active.job.kind,
                status="failure",
                code=packet.code,
            )
            worker.busy = False
            if self._active is active:
                self._active = None
            if self._state not in ("closing", "closed"):
                self._state = "ready"
            self._cond.notify_all()

    @staticmethod
    def _validate_result(kind: str, result: object) -> bool:
        if not isinstance(result, dict) or not _is_json_safe(result):
            return False
        if kind == "chat":
            try:
                AgentResult.model_validate(result)
            except Exception:
                return False
        return True

    def _manager_loop(self) -> None:
        try:
            while True:
                with self._cond:
                    action = self._select_action_locked()
                if action is None:
                    return
                kind, payload = action
                if kind == "launch":
                    self._launch_attempt()
                elif kind == "recover":
                    self._perform_recovery(payload)
                elif kind == "shutdown":
                    self._perform_shutdown()
                elif kind == "retire_cleanup":
                    self._perform_retire_cleanup()
        finally:
            with self._cond:
                self._state = "closed"
                self._manager_stop = True
                self._cond.notify_all()

    def _select_action_locked(self) -> tuple[str, Any] | None:
        while True:
            if self._manager_stop:
                return None
            if self._retiring_worker is not None:
                retiring = self._retiring_worker
                if self._process_status(retiring) != "dead":
                    if self._closing_requested:
                        self._state = "degraded"
                        self._cond.notify_all()
                    self._cond.wait(timeout=_WAIT_SLICE_SECONDS)
                    continue
                return ("retire_cleanup", None)
            if self._closing_requested:
                if self._worker is not None:
                    return ("shutdown", None)
                self._state = "closed"
                self._manager_stop = True
                self._cond.notify_all()
                return None
            if self._recovery_requested:
                context = self._recovery_context or {
                    "cause": "recovery",
                    "startup_failure": False,
                    "fatal": False,
                }
                self._recovery_context = None
                self._recovery_requested = False
                return ("recover", context)
            worker = self._worker
            if worker is not None:
                try:
                    event = worker.inbound.get_nowait()
                except queue.Empty:
                    event = None
                if event is not None:
                    self._handle_inbound_locked(worker, event)
                    continue
                now = self._clock()
                status = self._process_status(worker)
                if not worker.ready:
                    if now >= worker.startup_deadline:
                        self._mark_last_error_locked("startup_timeout", None)
                        self._start_recovery_locked(
                            "startup_timeout", startup_failure=True
                        )
                        continue
                    if status == "dead":
                        self._mark_last_error_locked("worker_crashed", None)
                        self._start_recovery_locked(
                            "worker_crashed", startup_failure=True
                        )
                        continue
                    remaining = worker.startup_deadline - now
                    self._cond.wait(timeout=min(max(remaining, 0.01), 0.25))
                    continue
                if status == "dead":
                    self._handle_worker_loss_locked(
                        worker, "worker_crashed", startup=False
                    )
                    continue
                self._cond.wait(timeout=0.25)
                continue

            if self._fatal_error:
                self._cond.wait(timeout=0.5)
                continue
            now = self._clock()
            if self._next_retry_at is None:
                self._next_retry_at = now
            if now >= self._next_retry_at:
                self._next_retry_at = None
                return ("launch", None)
            self._cond.wait(timeout=min(max(self._next_retry_at - now, 0.01), 0.25))

    def _launch_attempt(self) -> None:
        with self._cond:
            if self._closing_requested or self._fatal_error or self._manager_stop:
                return
            if self._worker is not None or self._retiring_worker is not None:
                return
            generation = self._generation + 1
            self._generation = generation
            self._state = "starting" if generation == 1 else "recovering"
            self._next_retry_at = None
            context = self._context
            target = self._spawn_target
            tail_args = self._spawn_args
            factory = self._process_factory
            name = f"legalqa-agent-worker-{generation}"

        parent_conn = None
        child_conn = None
        process = None
        handle: _WorkerHandle | None = None
        started = False
        try:
            parent_conn, child_conn = context.Pipe(duplex=True)
            args = (child_conn, generation, *tail_args)
            process = factory(context, target, args, name)
            with self._cond:
                abort_before_start = (
                    self._closing_requested or self._manager_stop or self._fatal_error
                )
            if abort_before_start:
                _close_connection(child_conn)
                _close_connection(parent_conn)
                if process is not None:
                    try:
                        process.close()
                    except Exception:
                        pass
                with self._cond:
                    self._cond.notify_all()
                return
            process.start()
            started = True
            _close_connection(child_conn)
            child_conn = None
            handle = _WorkerHandle(
                generation=generation,
                process=process,
                conn=parent_conn,
            )
            handle.started_at = self._clock()
            handle.startup_deadline = handle.started_at + self._startup_timeout_seconds
            thread = threading.Thread(
                target=self._io_loop,
                args=(handle,),
                name=f"legalqa-worker-io-{generation}",
                daemon=True,
            )
            handle.io_thread = thread
            parent_conn = None
            with self._cond:
                closing_race = (
                    self._closing_requested or self._manager_stop or self._fatal_error
                )
                if not closing_race:
                    thread.start()
                    handle.io_started = True
                    self._worker = handle
                    self._cond.notify_all()
                    return
            status = self._stop_worker_process(handle)
            if status != "dead":
                retirement_context = (
                    {"shutdown": True}
                    if self._closing_requested or self._manager_stop
                    else {
                        "cause": "fatal",
                        "startup_failure": False,
                        "fatal": True,
                    }
                )
                with self._cond:
                    self._retiring_worker = handle
                    self._retirement_context = retirement_context
                    self._state = "degraded"
                    self._cond.notify_all()
                return
            self._cleanup_worker_io(handle)
            with self._cond:
                if self._fatal_error:
                    self._state = "degraded"
                self._cond.notify_all()
            return
        except Exception:
            _close_connection(child_conn)
            if started and handle is not None:
                status = self._stop_worker_process(handle)
                if status != "dead":
                    with self._cond:
                        self._retiring_worker = handle
                        self._retirement_context = {
                            "cause": "spawn_failed",
                            "startup_failure": True,
                            "fatal": False,
                        }
                        if self._closing_requested:
                            self._retirement_context = {"shutdown": True}
                        self._last_error_code = "spawn_failed"
                        self._last_error_detail = None
                        self._state = "degraded"
                        self._cond.notify_all()
                    return
                self._cleanup_worker_io(handle)
            elif started and process is not None:
                status = self._stop_process(process)
                if status != "dead":
                    retired = _WorkerHandle(
                        generation=generation,
                        process=process,
                        conn=parent_conn,
                    )
                    parent_conn = None
                    with self._cond:
                        self._retiring_worker = retired
                        self._retirement_context = {
                            "cause": "spawn_failed",
                            "startup_failure": True,
                            "fatal": False,
                        }
                        if self._closing_requested:
                            self._retirement_context = {"shutdown": True}
                        self._last_error_code = "spawn_failed"
                        self._last_error_detail = None
                        self._state = "degraded"
                        self._cond.notify_all()
                    return
            else:
                if process is not None:
                    status = self._process_object_status(process)
                    if status != "dead":
                        if self._stop_process(process) != "dead":
                            retired = _WorkerHandle(
                                generation=generation,
                                process=process,
                                conn=parent_conn,
                            )
                            parent_conn = None
                            with self._cond:
                                self._retiring_worker = retired
                                self._retirement_context = {
                                    "cause": "spawn_failed",
                                    "startup_failure": True,
                                    "fatal": False,
                                }
                                if self._closing_requested:
                                    self._retirement_context = {"shutdown": True}
                                self._last_error_code = "spawn_failed"
                                self._last_error_detail = None
                                self._state = "degraded"
                                self._cond.notify_all()
                            return
                    try:
                        process.close()
                    except Exception:
                        pass
            _close_connection(parent_conn)
            parent_conn = None
            with self._cond:
                if handle is not None and self._worker is handle:
                    self._worker = None
                self._schedule_launch_failure_locked()

    def _schedule_launch_failure_locked(self) -> None:
        if self._closing_requested or self._manager_stop:
            self._cond.notify_all()
            return
        self._startup_failures += 1
        delay = self._backoff_for(self._startup_failures)
        self._next_retry_at = self._clock() + delay
        self._last_error_code = "spawn_failed"
        self._last_error_detail = None
        self._state = "degraded"
        self._cond.notify_all()

    def _backoff_for(self, failures: int) -> float:
        index = min(max(failures - 1, 0), len(self._backoff_seconds) - 1)
        return self._backoff_seconds[index]

    def _perform_recovery(self, context: dict[str, Any]) -> None:
        with self._cond:
            worker = self._worker
            self._worker = None
        if worker is not None:
            status = self._stop_worker_process(worker)
            if status != "dead":
                with self._cond:
                    self._retiring_worker = worker
                    self._retirement_context = context
                    self._state = "degraded"
                    self._last_error_code = (
                        self._last_error_code or "worker_exit_failed"
                    )
                    self._cond.notify_all()
                return
            self._cleanup_worker_io(worker)
        with self._cond:
            self._finish_recovery_locked(context)

    def _perform_retire_cleanup(self) -> None:
        with self._cond:
            worker = self._retiring_worker
            context = self._retirement_context
        if worker is not None:
            if self._stop_worker_process(worker) != "dead":
                with self._cond:
                    self._state = "degraded"
                    self._cond.notify_all()
                return
            self._cleanup_worker_io(worker)
        with self._cond:
            if self._retiring_worker is worker:
                self._retiring_worker = None
                self._retirement_context = None
            if self._closing_requested or (
                context is not None and context.get("shutdown")
            ):
                self._state = "closing"
                self._cond.notify_all()
                return
            self._finish_recovery_locked(
                context
                or {
                    "cause": "recovery",
                    "startup_failure": False,
                    "fatal": False,
                }
            )

    def _finish_recovery_locked(self, context: dict[str, Any]) -> None:
        if self._closing_requested:
            self._state = "closing"
            self._cond.notify_all()
            return
        if context.get("fatal"):
            self._fatal_error = True
            self._next_retry_at = None
            self._state = "degraded"
            self._cond.notify_all()
            return
        if context.get("startup_failure"):
            self._startup_failures += 1
            delay = self._backoff_for(self._startup_failures)
            self._next_retry_at = self._clock() + delay
            self._state = "degraded"
            self._cond.notify_all()
            return
        self._next_retry_at = self._clock()
        self._state = "recovering"
        self._cond.notify_all()

    def _perform_shutdown(self) -> None:
        with self._cond:
            worker = self._worker
            self._worker = None
            had_active = self._shutdown_had_active
        if worker is not None:
            if worker.ready and not worker.busy and not had_active:
                self._send_shutdown_command(worker)
                self._wait_for_process_exit(worker, self._shutdown_timeout_seconds)
            status = self._stop_worker_process(worker)
            if status != "dead":
                with self._cond:
                    self._retiring_worker = worker
                    self._retirement_context = {"shutdown": True}
                    self._state = "degraded"
                    self._cond.notify_all()
                return
            self._cleanup_worker_io(worker)
        with self._cond:
            self._cond.notify_all()

    def _send_shutdown_command(self, worker: _WorkerHandle) -> None:
        try:
            payload = encode_packet(
                ShutdownCommand(type="shutdown", generation=worker.generation),
                max_bytes=self._frame_limit_bytes,
            )
            worker.outbound.put_nowait(payload)
        except Exception:
            pass

    def _wait_for_process_exit(
        self, worker: _WorkerHandle, timeout_seconds: float
    ) -> bool:
        if self._process_status(worker) == "dead":
            return True
        end = time.monotonic() + max(0.0, timeout_seconds)
        while True:
            if self._process_status(worker) == "dead":
                return True
            remaining = end - time.monotonic()
            if remaining <= 0:
                return False
            try:
                worker.process.join(timeout=min(remaining, 0.05))
            except Exception:
                pass

    def _process_object_status(self, process: Any) -> str:
        if process is None:
            return "dead"
        try:
            alive = process.is_alive()
        except Exception:
            return "unknown"
        if alive is True:
            return "alive"
        if alive is False:
            return "dead"
        return "unknown"

    def _process_status(self, worker: _WorkerHandle) -> str:
        return self._process_object_status(worker.process)

    def _close_process_handle(self, process: Any) -> None:
        try:
            process.join(0)
        except Exception:
            pass
        try:
            process.close()
        except Exception:
            pass

    def _stop_process(self, process: Any) -> str:
        if process is None:
            return "dead"
        status = self._process_object_status(process)
        if status == "dead":
            self._close_process_handle(process)
            return "dead"
        for signal_process, grace in (
            (process.terminate, self._terminate_grace_seconds),
            (process.kill, self._kill_grace_seconds),
        ):
            try:
                signal_process()
            except Exception:
                pass
            try:
                process.join(grace)
            except Exception:
                pass
            status = self._process_object_status(process)
            if status == "dead":
                self._close_process_handle(process)
                return "dead"
        return "still_alive"

    def _stop_worker_process(self, worker: _WorkerHandle) -> str:
        return self._stop_process(worker.process)

    def _cleanup_worker_io(self, worker: _WorkerHandle) -> None:
        worker.stop_io.set()
        _close_connection(worker.conn)
        try:
            while True:
                worker.outbound.get_nowait()
        except queue.Empty:
            pass
        thread = worker.io_thread
        if (
            worker.io_started
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)
            if thread.is_alive():
                thread.join(timeout=1.0)

    def _notify_manager(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def _io_loop(self, worker: _WorkerHandle) -> None:
        conn = worker.conn
        try:
            while not worker.stop_io.is_set():
                try:
                    payload = worker.outbound.get_nowait()
                except queue.Empty:
                    payload = None
                if payload is not None:
                    try:
                        conn.send_bytes(payload)
                    except (OSError, EOFError, ValueError):
                        if not worker.stop_io.is_set():
                            worker.inbound.put(("io_error", None))
                            self._notify_manager()
                        return
                    continue
                try:
                    has_data = conn.poll(_IO_POLL_SECONDS)
                except (OSError, EOFError, ValueError):
                    if not worker.stop_io.is_set():
                        worker.inbound.put(("closed", None))
                        self._notify_manager()
                    return
                if not has_data:
                    continue
                try:
                    data = conn.recv_bytes(self._frame_limit_bytes)
                except EOFError:
                    if not worker.stop_io.is_set():
                        worker.inbound.put(("closed", None))
                        self._notify_manager()
                    return
                except (OSError, ValueError):
                    if not worker.stop_io.is_set():
                        worker.inbound.put(("frame_error", None))
                        self._notify_manager()
                    return
                if len(data) > self._frame_limit_bytes:
                    if not worker.stop_io.is_set():
                        worker.inbound.put(("frame_error", None))
                        self._notify_manager()
                    return
                worker.inbound.put(("frame", (data, self._clock())))
                self._notify_manager()
        except Exception:
            if not worker.stop_io.is_set():
                try:
                    worker.inbound.put(("io_error", None))
                except Exception:
                    pass
                self._notify_manager()


__all__ = [
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_STARTUP_TIMEOUT_SECONDS",
    "WorkerSupervisor",
]
