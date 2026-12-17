from __future__ import annotations

import json
import multiprocessing as mp
import secrets
import select
import socket
import struct
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from legal_scraper.research_agent.supervisor import WorkerSupervisor
    from legal_scraper.research_agent.worker import WorkerJob, WorkerReply


def _spawn_context():
    return mp.get_context("spawn")


_SPAWN = _spawn_context()
_SNAPSHOT_PROBE_IDENTITY = {
    "documents_loaded": 2,
    "empty_reference_documents": 1,
    "document_identity_digest": "f2c14a27bff8b2537eb5837e64b1522115a8b095f7caae0baffd05c50329247f",
    "empty_reference_document_identities_digest": "53b7066caca1de15bc3ba822ba000cafaea5ff17ad1ce8cf0bdfb0c071ac46c6",
    "provision_identity_digest": "1e0e1e28e07434fb22f2b968381c243364f55a017d2aef377103d61422a0fc22",
    "amendment_relation_digest": "0277f996892c50fdd8e2c6a792e9a5e22f3863acc5c1e4c07ccb557ff2ceab05",
}
_PROGRESS_EVENT = {
    "schema_version": 1,
    "event": "phase_start",
    "sequence": 1,
    "generation": 1,
    "request_id": "req_progress",
    "relative_ms": 0,
    "phase": "research_model",
    "tool": None,
    "span_id": 1,
    "code": None,
    "duration_ms": None,
    "model_started": 1,
    "model_completed": 0,
    "tool_started": 0,
    "tool_completed": 0,
}


def _make_control(**overrides: Any) -> dict[str, Any]:
    control: dict[str, Any] = {
        "attempts": _SPAWN.Value("i", 0),
        "jobs_received": _SPAWN.Value("i", 0),
        "a_executions": _SPAWN.Value("i", 0),
        "b_executions": _SPAWN.Value("i", 0),
        "c_executions": _SPAWN.Value("i", 0),
        "idle_crash_count": _SPAWN.Value("i", 0),
        "job_received": _SPAWN.Event(),
        "release_job": _SPAWN.Event(),
        "shutdown_seen": _SPAWN.Event(),
        "never": _SPAWN.Event(),
        "first_attempt_started": _SPAWN.Event(),
        "late_send": _SPAWN.Event(),
        "late_sent": _SPAWN.Event(),
        "late_result_sent": _SPAWN.Event(),
        "progress_sent": _SPAWN.Event(),
        "recovery_started": _SPAWN.Event(),
        "stubborn_release": _SPAWN.Event(),
        "crash_release": _SPAWN.Event(),
        "hang_questions": (),
        "gated_questions": (),
        "crash_questions": (),
        "late_questions": (),
        "progress_questions": (),
        "partial_questions": (),
        "corrupt_questions": (),
        "oversize_questions": (),
        "fail_questions": {},
        "emit_progress_before_hang": False,
        "oversize_payload_bytes": 4096,
        "deep_nested_questions": (),
    }
    control.update(overrides)
    return control


def _send_packet(conn: Any, packet: dict[str, Any]) -> None:
    conn.send_bytes(
        json.dumps(packet, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _ready_packet(generation: int) -> dict[str, Any]:
    return {"type": "ready", "generation": generation}


def _progress_packet(generation: int, request_id: str) -> dict[str, Any]:
    event = dict(_PROGRESS_EVENT)
    event["generation"] = generation
    event["request_id"] = request_id
    return {
        "type": "progress",
        "generation": generation,
        "request_id": request_id,
        "event": event,
    }


def _result_payload(question: str) -> dict[str, Any]:
    return {
        "status": "answered",
        "answer": f"answer:{question}",
        "claims": [],
        "evidence": [],
        "trace": [],
        "stop_reason": "verified",
        "usage": {
            "model_calls": 1,
            "tool_calls": 0,
            "input_tokens": 2,
            "output_tokens": 1,
            "elapsed_ms": 1,
        },
        "strategy": "agent",
        "missing": [],
    }


def _send_result(conn: Any, generation: int, request_id: str, result: Any) -> None:
    _send_packet(
        conn,
        {
            "type": "result",
            "generation": generation,
            "request_id": request_id,
            "result": result,
        },
    )


def _serve_jobs(conn: Any, generation: int, control: dict[str, Any]) -> None:
    while True:
        try:
            raw = conn.recv_bytes()
        except (EOFError, OSError):
            return
        try:
            command = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return
        if not isinstance(command, dict):
            return
        if command.get("type") == "shutdown":
            control["shutdown_seen"].set()
            return
        if command.get("type") != "job":
            continue
        job = command
        question = job.get("question")
        request_id = str(job.get("request_id"))
        kind = job.get("kind")
        control["jobs_received"].value += 1
        if question == "A":
            control["a_executions"].value += 1
        elif question == "B":
            control["b_executions"].value += 1
        elif question == "C":
            control["c_executions"].value += 1

        if question in control["partial_questions"]:
            control["job_received"].set()
            conn.send_bytes(b'{"type":"result","generation":1')
            return
        if question in control["corrupt_questions"]:
            control["job_received"].set()
            conn.send_bytes(b"{not-json")
            return
        if question in control["oversize_questions"]:
            control["job_received"].set()
            conn.send_bytes(b"x" * control["oversize_payload_bytes"])
            return
        if question in control["crash_questions"]:
            control["job_received"].set()
            return
        if question in control["fail_questions"]:
            code, fatal = control["fail_questions"][question]
            control["job_received"].set()
            _send_packet(
                conn,
                {
                    "type": "failure",
                    "generation": generation,
                    "request_id": request_id,
                    "stage": "job",
                    "code": code,
                    "detail": None,
                    "fatal": bool(fatal),
                },
            )
            continue
        if question in control["gated_questions"]:
            control["job_received"].set()
            control["release_job"].wait()
            _send_result(conn, generation, request_id, _result_payload(str(question)))
            continue
        if question in control["deep_nested_questions"]:
            control["job_received"].set()
            deep_frame = (
                b'{"type":"result","generation":1,"request_id":"req_deep","result":'
                + b'{"nested":'
                + b"[" * 2000
                + b"0"
                + b"]" * 2000
                + b"}}}"
            )
            conn.send_bytes(deep_frame)
            return
        if question in control["late_questions"]:
            control["job_received"].set()
            control["late_send"].wait()
            _send_packet(conn, _progress_packet(generation, request_id))
            control["late_sent"].set()
            _send_result(conn, generation, request_id, _result_payload(str(question)))
            control["late_result_sent"].set()
            control["never"].wait()
            return
        if question in control["progress_questions"]:
            _send_packet(conn, _progress_packet(generation, request_id))
            control["progress_sent"].set()
            _send_result(conn, generation, request_id, _result_payload(str(question)))
            continue
        if question in control["hang_questions"]:
            if control["emit_progress_before_hang"]:
                _send_packet(conn, _progress_packet(generation, request_id))
                control["progress_sent"].set()
            control["job_received"].set()
            control["never"].wait()
            return
        if kind == "probe":
            _send_result(
                conn,
                generation,
                request_id,
                {
                    "documents": 2,
                    "retrieval_nodes": 4,
                    "missing_indexes": [],
                    "offline_indexes": [],
                    "incomplete_embeddings": [],
                },
            )
            control["job_received"].set()
            continue
        _send_result(conn, generation, request_id, _result_payload(str(question)))
        control["job_received"].set()


def _worker_target(conn: Any, generation: int, control: dict[str, Any]) -> None:
    control["attempts"].value += 1
    _send_packet(conn, _ready_packet(generation))
    _serve_jobs(conn, generation, control)


def _init_hang_target(conn: Any, generation: int, control: dict[str, Any]) -> None:
    control["attempts"].value += 1
    if control["attempts"].value == 1:
        control["first_attempt_started"].set()
        control["never"].wait()
        return
    _send_packet(conn, _ready_packet(generation))
    _serve_jobs(conn, generation, control)


def _crash_idle_once_target(
    conn: Any, generation: int, control: dict[str, Any]
) -> None:
    control["attempts"].value += 1
    _send_packet(conn, _ready_packet(generation))
    if control["idle_crash_count"].value == 0:
        control["idle_crash_count"].value = 1
        return
    _serve_jobs(conn, generation, control)


def _hang_on_recovery_target(
    conn: Any, generation: int, control: dict[str, Any]
) -> None:
    control["attempts"].value += 1
    if control["attempts"].value >= 2:
        control["recovery_started"].set()
        control["never"].wait()
        return
    _send_packet(conn, _ready_packet(generation))
    _serve_jobs(conn, generation, control)


def _stubborn_ready_target(conn: Any, generation: int, control: dict[str, Any]) -> None:
    control["attempts"].value += 1
    _send_packet(conn, _ready_packet(generation))
    control["stubborn_release"].wait()


def _stubborn_startup_failure_target(
    conn: Any, generation: int, control: dict[str, Any]
) -> None:
    control["attempts"].value += 1
    if control["attempts"].value == 1:
        _send_packet(
            conn,
            {
                "type": "failure",
                "generation": generation,
                "request_id": None,
                "stage": "startup",
                "code": "network_error",
                "detail": None,
                "fatal": False,
            },
        )
        control["stubborn_release"].wait()
        return
    _send_packet(conn, _ready_packet(generation))
    _serve_jobs(conn, generation, control)


class _OversizeResultRuntime:
    def __init__(self, generation: int) -> None:
        self._generation = generation

    def execute(self, job: Any, *, emit_progress: Any) -> dict[str, Any]:
        if self._generation == 1:
            return {
                "status": "answered",
                "answer": "x" * 2000,
                "claims": [],
                "evidence": [],
                "trace": [],
                "stop_reason": "verified",
                "usage": {
                    "model_calls": 1,
                    "tool_calls": 0,
                    "input_tokens": 2,
                    "output_tokens": 2,
                    "elapsed_ms": 1,
                },
                "strategy": "agent",
                "missing": [],
            }
        return _result_payload(str(job.question))

    def close(self) -> None:
        return None


def _oversize_result_target(
    conn: Any, generation: int, control: dict[str, Any]
) -> None:
    from legal_scraper.research_agent.worker import WorkerSession

    control["attempts"].value += 1
    session = WorkerSession(
        conn,
        _OversizeResultRuntime(generation),
        generation=generation,
        frame_limit_bytes=512,
    )
    session.serve()


class _SnapshotProbeRuntime:
    def __init__(self, generation: int, control: dict[str, Any]) -> None:
        self._generation = generation
        self._control = control

    def execute(self, job: Any, *, emit_progress: Any) -> dict[str, Any]:
        self._control["jobs_received"].value += 1
        if not getattr(job, "snapshot_probe", False):
            raise RuntimeError("expected snapshot probe job")
        self._control["job_received"].set()
        if self._generation == 1:
            self._control["never"].wait()
            return {}
        return {
            "documents": 2,
            "retrieval_nodes": 4,
            "missing_indexes": [],
            "offline_indexes": [],
            "incomplete_embeddings": [],
            **_SNAPSHOT_PROBE_IDENTITY,
        }

    def close(self) -> None:
        return None


def _snapshot_probe_target(conn: Any, generation: int, control: dict[str, Any]) -> None:
    from legal_scraper.research_agent.worker import WorkerSession

    control["attempts"].value += 1
    session = WorkerSession(
        conn,
        _SnapshotProbeRuntime(generation, control),
        generation=generation,
    )
    session.serve()


def _uncertain_target(conn: Any, generation: int, control: dict[str, Any]) -> None:
    control["attempts"].value += 1
    _send_packet(conn, _ready_packet(generation))
    if control["attempts"].value == 1:
        control["crash_release"].wait()
        return
    _serve_jobs(conn, generation, control)


def _releasable_hang_target(
    conn: Any, generation: int, control: dict[str, Any]
) -> None:
    control["attempts"].value += 1
    _send_packet(conn, _ready_packet(generation))
    while True:
        try:
            raw = conn.recv_bytes()
        except (EOFError, OSError):
            return
        try:
            command = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return
        if not isinstance(command, dict):
            return
        if command.get("type") == "shutdown":
            control["shutdown_seen"].set()
            return
        if command.get("type") != "job":
            continue
        question = command.get("question")
        request_id = str(command.get("request_id"))
        control["jobs_received"].value += 1
        if question == "A":
            control["a_executions"].value += 1
            control["job_received"].set()
            control["stubborn_release"].wait()
            return
        if question == "B":
            control["b_executions"].value += 1
        _send_result(conn, generation, request_id, _result_payload(str(question)))
        control["job_received"].set()


class _FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self._now = float(now)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += float(seconds)


class _ManagerOnlyClock:
    def __init__(self, base: float = 1000.0, late_value: float = 1011.0) -> None:
        self.base = float(base)
        self.late_value = float(late_value)
        self.late = False

    def __call__(self) -> float:
        if self.late and threading.current_thread().name == "legalqa-worker-supervisor":
            return self.late_value
        return self.base


class _SocketFramedConnection:
    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buffer = bytearray()
        self._closed = False

    def reply_dup(self) -> "_SocketFramedConnection":
        return _SocketFramedConnection(self._sock.dup())

    def poll(self, timeout: float = 0.0) -> bool:
        if self._closed:
            return False
        if self._buffer:
            return True
        readable, _, _ = select.select([self._sock], [], [], timeout)
        return bool(readable)

    def _recv_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            chunk = self._sock.recv(max(1, count - len(self._buffer)))
            if not chunk:
                if not self._buffer:
                    raise EOFError
                raise OSError("got end of file during message")
            self._buffer.extend(chunk)
        data = bytes(self._buffer[:count])
        del self._buffer[:count]
        return data

    def recv_bytes(self, maxlength: int | None = None) -> bytes:
        header = self._recv_exact(4)
        size = struct.unpack("!i", header)[0]
        if maxlength is not None and size > maxlength:
            raise OSError("bad message length")
        return self._recv_exact(size)

    def send_bytes(self, data: bytes) -> None:
        payload = struct.pack("!i", len(data)) + bytes(data)
        self._sock.sendall(payload)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass


class _SocketContext:
    def Pipe(
        self, duplex: bool = True
    ) -> tuple[_SocketFramedConnection, _SocketFramedConnection]:
        first, second = socket.socketpair()
        return _SocketFramedConnection(first), _SocketFramedConnection(second)


class _ScriptedProcess:
    def __init__(
        self,
        generation: int,
        conn: _SocketFramedConnection,
        control: dict[str, Any],
    ) -> None:
        self._generation = generation
        self._conn = conn
        self._control = control
        self._alive = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def start(self) -> None:
        self._alive.set()
        self._thread = threading.Thread(
            target=self._run,
            name=f"scripted-worker-{self._generation}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            if self._generation == 1:
                self._conn.send_bytes(
                    json.dumps(_ready_packet(1), separators=(",", ":")).encode()
                )
                self._conn.recv_bytes()
                self._conn._sock.sendall(struct.pack("!i", 100) + b'{"type":"result"')
                self._conn.close()
                return
            self._conn.send_bytes(
                json.dumps(
                    _ready_packet(self._generation), separators=(",", ":")
                ).encode()
            )
            while not self._stop.is_set():
                try:
                    raw = self._conn.recv_bytes()
                except (EOFError, OSError, ValueError):
                    return
                command = json.loads(raw.decode("utf-8"))
                if command.get("type") == "shutdown":
                    return
                if command.get("type") != "job":
                    continue
                question = str(command.get("question"))
                request_id = str(command.get("request_id"))
                self._control["jobs_received"].value += 1
                if question == "B":
                    self._control["b_executions"].value += 1
                self._conn.send_bytes(
                    json.dumps(
                        {
                            "type": "result",
                            "generation": self._generation,
                            "request_id": request_id,
                            "result": _result_payload(question),
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
        except (OSError, EOFError, ValueError):
            pass
        finally:
            self._alive.clear()

    def terminate(self) -> None:
        self._stop.set()
        self._conn.close()

    def kill(self) -> None:
        self.terminate()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
            if not self._thread.is_alive():
                self._alive.clear()

    def is_alive(self) -> bool:
        return self._alive.is_set()

    def close(self) -> None:
        self._closed = True


class _AttemptRecorder:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.times: list[float] = []

    def record(self, now: float) -> None:
        with self.cond:
            self.times.append(now)
            self.cond.notify_all()

    def wait_count(self, count: int, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        with self.cond:
            while len(self.times) < count:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return False
                self.cond.wait(timeout=remaining)
            return True


class _FailProcess:
    def __init__(self) -> None:
        self._started = False

    def start(self) -> None:
        raise RuntimeError("deterministic spawn failure")

    def is_alive(self) -> bool:
        return False

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None

    def join(self, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        self._started = True


class _TrackedProcess:
    def __init__(self, inner: Any, tracker: "_Tracker") -> None:
        self._inner = inner
        self._tracker = tracker
        self._closed = False

    def start(self) -> None:
        self._inner.start()
        self._tracker.note_start(self)

    def is_alive(self) -> bool:
        if self._closed:
            return False
        try:
            alive = self._inner.is_alive()
        except ValueError:
            alive = False
        if not alive:
            self._tracker.note_change()
        return alive

    def terminate(self) -> None:
        if not self._closed:
            try:
                self._inner.terminate()
            except ValueError:
                pass

    def kill(self) -> None:
        if not self._closed:
            try:
                self._inner.kill()
            except ValueError:
                pass

    def join(self, timeout: float | None = None) -> None:
        if self._closed:
            return
        try:
            self._inner.join(timeout)
        except ValueError:
            pass
        self._tracker.note_change()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._inner.close()
        except ValueError:
            pass
        self._closed = True
        self._tracker.note_change()

    @property
    def pid(self) -> int | None:
        return self._inner.pid

    @property
    def exitcode(self) -> int | None:
        return self._inner.exitcode


class _LateResultTrackedProcess(_TrackedProcess):
    def __init__(
        self,
        inner: Any,
        tracker: "_Tracker",
        result_sent: Any,
    ) -> None:
        super().__init__(inner, tracker)
        self._result_sent = result_sent

    def terminate(self) -> None:
        self._result_sent.wait(timeout=2.0)
        super().terminate()

    def kill(self) -> None:
        self._result_sent.wait(timeout=2.0)
        super().kill()


class _UncertainTrackedProcess(_TrackedProcess):
    def __init__(self, inner: Any, tracker: "_Tracker") -> None:
        super().__init__(inner, tracker)
        self.uncertain = False

    def is_alive(self) -> bool:
        if self.uncertain:
            raise RuntimeError("deterministic is_alive failure")
        return super().is_alive()


class _StubbornTrackedProcess(_TrackedProcess):
    def __init__(self, inner: Any, tracker: _Tracker, *, block_signals: bool) -> None:
        super().__init__(inner, tracker)
        self._block_signals = block_signals

    def terminate(self) -> None:
        if not self._block_signals:
            super().terminate()

    def kill(self) -> None:
        if not self._block_signals:
            super().kill()


class _Tracker:
    def __init__(self) -> None:
        self.cond = threading.Condition(threading.RLock())
        self.processes: list[_TrackedProcess] = []
        self.max_live_workers = 0

    def _update_live(self) -> None:
        live = 0
        for process in self.processes:
            if process._closed:
                continue
            try:
                if process._inner.is_alive():
                    live += 1
            except ValueError:
                pass
        self.max_live_workers = max(self.max_live_workers, live)

    def note_start(self, process: _TrackedProcess) -> None:
        with self.cond:
            self.processes.append(process)
            self._update_live()
            self.cond.notify_all()

    def note_change(self) -> None:
        with self.cond:
            if self.processes:
                self._update_live()
            self.cond.notify_all()

    def factory(self, ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        return _TrackedProcess(
            ctx.Process(target=target, args=args, name=name, daemon=True),
            self,
        )

    def wait_until(self, predicate: Any, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        with self.cond:
            while not predicate():
                remaining = end - time.monotonic()
                if remaining <= 0:
                    return bool(predicate())
                self.cond.wait(timeout=remaining)
            return True

    def all_processes_dead_and_closed(self) -> bool:
        return all(
            process._closed and not process.is_alive() for process in self.processes
        )

    def assert_clean(self) -> None:
        assert self.max_live_workers == 1
        assert self.all_processes_dead_and_closed()
        assert _live_worker_threads() == []


def _live_worker_threads() -> list[threading.Thread]:
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("legalqa-worker-")
    ]


def _wait_until(predicate: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        threading.Event().wait(0.005)
    return bool(predicate())


def _make_job(
    generation: int,
    *,
    question: str = "B",
    kind: str = "chat",
    deadline_at: float = 2000.0,
    request_id: str | None = None,
    variant: str | None = None,
    snapshot_probe: bool = False,
) -> WorkerJob:
    from legal_scraper.research_agent.worker import WorkerJob

    if kind == "probe":
        return WorkerJob(
            generation=generation,
            request_id=request_id or secrets.token_hex(8),
            kind="probe",
            question=None,
            history=[],
            session_id="probe_session",
            deadline_at=deadline_at,
            snapshot_probe=snapshot_probe,
        )
    values: dict[str, Any] = {
        "generation": generation,
        "request_id": request_id or secrets.token_hex(8),
        "kind": kind,
        "question": question,
        "history": [],
        "session_id": "test_session_abc",
        "deadline_at": deadline_at,
    }
    if kind == "eval":
        values["variant"] = variant or "agent"
    return WorkerJob(**values)


def _execute_in_thread(
    supervisor: WorkerSupervisor,
    job: WorkerJob,
    deadline_at: float,
) -> tuple[threading.Thread, dict[str, Any]]:
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["reply"] = supervisor.execute(job, deadline_at=deadline_at)
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, outcome


def _recv_reply_or_raise(
    thread: threading.Thread,
    outcome: dict[str, Any],
    timeout: float = 5.0,
) -> WorkerReply:
    thread.join(timeout=timeout)
    assert not thread.is_alive(), "execute did not return"
    assert "error" not in outcome, outcome.get("error")
    return outcome["reply"]


def _make_supervisor(
    *,
    control: dict[str, Any],
    tracker: _Tracker,
    clock: Any,
    target: Any = _worker_target,
    startup_timeout_seconds: float = 30.0,
    backoff_seconds: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0),
    frame_limit_bytes: int | None = None,
    shutdown_timeout_seconds: float = 2.0,
    terminate_grace_seconds: float = 2.0,
    kill_grace_seconds: float = 2.0,
    process_factory: Any = None,
    context: Any = None,
) -> WorkerSupervisor:
    from legal_scraper.research_agent.supervisor import WorkerSupervisor
    from legal_scraper.research_agent.worker import MAX_FRAME_BYTES

    return WorkerSupervisor(
        frame_limit_bytes=(
            MAX_FRAME_BYTES if frame_limit_bytes is None else frame_limit_bytes
        ),
        startup_timeout_seconds=startup_timeout_seconds,
        backoff_seconds=backoff_seconds,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        terminate_grace_seconds=terminate_grace_seconds,
        kill_grace_seconds=kill_grace_seconds,
        clock=clock,
        spawn_target=target,
        spawn_args=(control,),
        process_factory=process_factory or tracker.factory,
        context=context,
    )


def test_hung_job_recovers_without_client_restart():
    control = _make_control(hang_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    assert old_generation == 1
    assert supervisor.state() == "ready"

    job_a = _make_job(
        old_generation,
        question="A",
        request_id="req_hung_a",
        deadline_at=clock() + 10.0,
    )
    thread, outcome = _execute_in_thread(supervisor, job_a, clock() + 10.0)
    assert control["job_received"].wait(timeout=10.0)
    assert supervisor.state() == "busy"

    clock.advance(11.0)
    reply_a = _recv_reply_or_raise(thread, outcome)
    assert reply_a.status == "timeout"
    assert reply_a.code == "timeout"
    assert reply_a.result is None
    assert reply_a.generation == old_generation
    assert reply_a.request_id == "req_hung_a"
    assert reply_a.waited_ms is not None
    assert reply_a.waited_ms >= 0

    assert supervisor.wait_ready(10.0)
    assert supervisor.state() == "ready"
    new_generation = supervisor.generation
    assert new_generation == old_generation + 1
    assert tracker.wait_until(
        lambda: len(tracker.processes) >= 2 and not tracker.processes[0].is_alive()
    )
    assert tracker.max_live_workers == 1

    job_b = _make_job(
        new_generation,
        question="B",
        request_id="req_ok_b",
        deadline_at=clock() + 10.0,
    )
    reply_b = supervisor.execute(job_b, deadline_at=clock() + 10.0)
    assert reply_b.status == "result"
    assert reply_b.result is not None
    assert reply_b.result["answer"] == "answer:B"
    assert reply_b.generation == new_generation
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    assert control["jobs_received"].value == 2

    supervisor.close()
    assert supervisor.state() == "closed"
    assert control["shutdown_seen"].wait(timeout=2.0)
    processes_before = len(tracker.processes)
    supervisor.close()
    assert len(tracker.processes) == processes_before
    tracker.assert_clean()


def test_progress_packet_is_forwarded_and_recorded():
    control = _make_control(progress_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    job = _make_job(
        supervisor.generation,
        question="A",
        request_id="req_progress",
        deadline_at=clock() + 10.0,
    )

    reply = supervisor.execute(job, deadline_at=clock() + 10.0)

    assert reply.status == "result"
    assert supervisor.last_progress is not None
    assert supervisor.last_progress["phase"] == "research_model"
    assert supervisor.last_progress["event"] == "phase_start"
    assert control["progress_sent"].wait(timeout=2.0)
    supervisor.close()
    tracker.assert_clean()


def test_timeout_before_final_packet_keeps_last_progress():
    control = _make_control(hang_questions=("A",), emit_progress_before_hang=True)
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    job = _make_job(
        old_generation,
        question="A",
        deadline_at=clock() + 5.0,
    )
    thread, outcome = _execute_in_thread(supervisor, job, clock() + 5.0)
    assert control["job_received"].wait(timeout=10.0)
    assert control["progress_sent"].wait(timeout=10.0)
    assert _wait_until(lambda: supervisor.last_progress is not None)

    clock.advance(6.0)
    reply = _recv_reply_or_raise(thread, outcome)

    assert reply.status == "timeout"
    assert reply.progress is not None
    assert reply.progress["phase"] == "research_model"
    assert reply.waited_ms is not None
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    supervisor.close()
    tracker.assert_clean()


def test_idle_worker_crash_is_replaced():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_crash_idle_once_target,
    )
    supervisor.start()
    assert tracker.wait_until(lambda: control["attempts"].value >= 2, timeout=10.0)
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == 2
    assert supervisor.state() == "ready"
    reply = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "result"
    assert control["a_executions"].value == 0
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_busy_worker_crash_returns_infrastructure_failure_and_recovers():
    control = _make_control(crash_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "worker_crashed"
    assert reply_a.result is None
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_nonfatal_job_failure_does_not_restart_or_replay():
    control = _make_control(fail_questions={"A": ("rate_limited", False)})
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(generation, question="A", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "rate_limited"
    assert supervisor.state() == "ready"
    assert supervisor.generation == generation
    assert len(tracker.processes) == 1
    reply_b = supervisor.execute(
        _make_job(generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply_b.status == "result"
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_fatal_configuration_job_failure_degrades_without_restart():
    control = _make_control(fail_questions={"A": ("unauthorized", True)})
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "unauthorized"
    assert _wait_until(lambda: supervisor.state() == "degraded")
    assert supervisor.last_error_code == "unauthorized"
    assert supervisor.generation == generation
    assert len(tracker.processes) == 1
    assert control["a_executions"].value == 1
    assert supervisor.wait_ready(0.05) is False
    assert len(tracker.processes) == 1
    supervisor.close()
    tracker.assert_clean()


def test_internal_timeout_failure_recovers_without_replay():
    control = _make_control(fail_questions={"A": ("timeout", True)})
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "timeout"
    assert reply_a.code == "timeout"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_two_callers_compete_without_queueing_second_chat():
    control = _make_control(gated_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    generation = supervisor.generation

    first_thread, first_outcome = _execute_in_thread(
        supervisor,
        _make_job(generation, question="A", deadline_at=clock() + 30.0),
        clock() + 30.0,
    )
    assert control["job_received"].wait(timeout=10.0)
    assert supervisor.state() == "busy"

    second_reply = supervisor.execute(
        _make_job(generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert second_reply.status == "failure"
    assert second_reply.code == "busy"
    assert control["jobs_received"].value == 1
    assert control["b_executions"].value == 0
    control["release_job"].set()
    first_reply = _recv_reply_or_raise(first_thread, first_outcome)
    assert first_reply.status == "result"
    assert supervisor.state() == "ready"
    supervisor.close()
    tracker.assert_clean()


def test_spawn_failure_backoff_follows_fake_clock_schedule():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    recorder = _AttemptRecorder()
    failures = 7

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        recorder.record(clock())
        if len(recorder.times) <= failures:
            return _FailProcess()
        return tracker.factory(ctx, target, args, name)

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        process_factory=factory,
        startup_timeout_seconds=30.0,
        backoff_seconds=(1.0, 2.0, 4.0, 8.0, 16.0, 30.0),
    )
    supervisor.start()
    assert recorder.wait_count(1, timeout=5.0)
    assert _wait_until(lambda: supervisor.state() == "degraded")

    expected_times = [1000.0, 1001.0, 1003.0, 1007.0, 1015.0, 1031.0, 1061.0, 1091.0]
    for index in range(1, len(expected_times)):
        delta = expected_times[index] - expected_times[index - 1]
        clock.advance(delta - 0.01)
        assert supervisor.wait_ready(0.05) is False
        assert len(recorder.times) == index
        clock.advance(0.01)
        if index == len(expected_times) - 1:
            assert supervisor.wait_ready(5.0) is True
        else:
            assert supervisor.wait_ready(0.05) is False
            assert recorder.wait_count(index + 1, timeout=5.0)

    assert recorder.times == expected_times
    assert supervisor.state() == "ready"
    assert control["attempts"].value == 1
    assert tracker.max_live_workers == 1
    supervisor.close()
    tracker.assert_clean()


def test_hung_initialization_times_out_and_retries_with_backoff():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_init_hang_target,
        startup_timeout_seconds=5.0,
        backoff_seconds=(1.0, 2.0),
    )
    supervisor.start()
    assert control["first_attempt_started"].wait(timeout=10.0)
    assert supervisor.state() == "starting"
    assert supervisor.wait_ready(0.0) is False

    clock.advance(5.0)
    assert supervisor.wait_ready(0.05) is False
    assert _wait_until(lambda: supervisor.state() == "degraded")
    assert supervisor.last_error_code == "startup_timeout"
    assert supervisor.generation == 1
    assert control["attempts"].value == 1
    assert tracker.wait_until(
        lambda: len(tracker.processes) == 1 and not tracker.processes[0].is_alive()
    )
    assert tracker.max_live_workers == 1

    clock.advance(1.0)
    assert supervisor.wait_ready(10.0) is True
    assert supervisor.state() == "ready"
    assert supervisor.generation == 2
    assert control["attempts"].value == 2
    assert tracker.max_live_workers == 1
    reply = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_partial_frame_during_job_recovers():
    control = _make_control(partial_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "protocol_error"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_corrupt_json_frame_triggers_recovery():
    control = _make_control(corrupt_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "protocol_error"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_oversize_frame_is_rejected_and_worker_replaced():
    control = _make_control(oversize_questions=("A",), oversize_payload_bytes=2048)
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        frame_limit_bytes=1024,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "protocol_error"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_late_progress_and_result_after_deadline_are_rejected():
    control = _make_control(late_questions=("A",))
    tracker = _Tracker()
    clock = _ManagerOnlyClock(base=1000.0, late_value=1011.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _LateResultTrackedProcess(inner, tracker, control["late_result_sent"])

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        process_factory=factory,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    job_a = _make_job(
        old_generation,
        question="A",
        request_id="req_late",
        deadline_at=1010.0,
    )
    thread, outcome = _execute_in_thread(supervisor, job_a, 1010.0)
    assert control["job_received"].wait(timeout=10.0)

    clock.late = True
    control["late_send"].set()
    reply_a = _recv_reply_or_raise(thread, outcome)

    assert reply_a.status == "timeout"
    assert reply_a.result is None
    assert reply_a.progress is None
    assert supervisor.last_progress is None
    assert control["late_sent"].wait(timeout=2.0)
    # The child sets this only after its result send_bytes completed; the test
    # process wrapper defers termination until then, and the execute-thread clock
    # is frozen before the deadline, so the timeout reply proves the supervisor
    # received and rejected the late result (not merely expired independently).
    assert control["late_result_sent"].wait(timeout=2.0)
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=1100.0),
        deadline_at=1100.0,
    )
    assert reply_b.status == "result"
    assert control["a_executions"].value == 1
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_two_consecutive_hang_cycles():
    control = _make_control(hang_questions=("A", "C"))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    first_generation = supervisor.generation

    for question in ("A", "C"):
        control["job_received"].clear()
        job = _make_job(
            supervisor.generation,
            question=question,
            deadline_at=clock() + 10.0,
        )
        thread, outcome = _execute_in_thread(supervisor, job, clock() + 10.0)
        assert control["job_received"].wait(timeout=10.0)
        clock.advance(11.0)
        reply = _recv_reply_or_raise(thread, outcome)
        assert reply.status == "timeout"
        assert supervisor.wait_ready(10.0)
        assert supervisor.state() == "ready"
        if question == "A":
            assert supervisor.generation == first_generation + 1
            reply_b = supervisor.execute(
                _make_job(
                    supervisor.generation,
                    question="B",
                    deadline_at=clock() + 10.0,
                ),
                deadline_at=clock() + 10.0,
            )
            assert reply_b.status == "result"
        else:
            assert supervisor.generation == first_generation + 2
            reply_b = supervisor.execute(
                _make_job(
                    supervisor.generation,
                    question="B",
                    deadline_at=clock() + 10.0,
                ),
                deadline_at=clock() + 10.0,
            )
            assert reply_b.status == "result"

    assert control["a_executions"].value == 1
    assert control["c_executions"].value == 1
    assert control["b_executions"].value == 2
    assert control["jobs_received"].value == 4
    assert tracker.max_live_workers == 1
    supervisor.close()
    tracker.assert_clean()


def test_shutdown_during_recovery_does_not_spawn_new_worker():
    control = _make_control(hang_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_hang_on_recovery_target,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    thread, outcome = _execute_in_thread(
        supervisor,
        _make_job(old_generation, question="A", deadline_at=clock() + 5.0),
        clock() + 5.0,
    )
    assert control["job_received"].wait(timeout=10.0)
    clock.advance(6.0)
    reply = _recv_reply_or_raise(thread, outcome)
    assert reply.status == "timeout"
    assert control["recovery_started"].wait(timeout=10.0)
    assert _wait_until(lambda: supervisor.state() == "recovering")

    supervisor.close()

    assert supervisor.state() == "closed"
    assert control["attempts"].value == 2
    processes_before = len(tracker.processes)
    supervisor.close()
    assert len(tracker.processes) == processes_before
    assert control["attempts"].value == 2
    assert supervisor.wait_ready(0.05) is False
    after_close = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert after_close.status == "failure"
    assert len(tracker.processes) == processes_before
    tracker.assert_clean()


def test_result_deadline_rechecked_after_validation():
    control = _make_control()
    tracker = _Tracker()
    clock = _ManagerOnlyClock(base=1000.0, late_value=1011.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    def expire_while_validating(kind: str, result: object) -> bool:
        clock.late = True
        return True

    supervisor._validate_result = expire_while_validating  # type: ignore[method-assign]
    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=1010.0),
        deadline_at=1010.0,
    )

    assert reply_a.status == "timeout"
    assert reply_a.code == "timeout"
    assert reply_a.result is None
    assert supervisor.wait_ready(10.0)
    assert supervisor.state() == "ready"
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=1100.0),
        deadline_at=1100.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_deeply_nested_frame_recovers_as_protocol_error():
    control = _make_control(deep_nested_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "protocol_error"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_process_status_exception_does_not_spawn_replacement_until_exit():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _UncertainTrackedProcess(inner, tracker)

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_uncertain_target,
        process_factory=factory,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    process = tracker.processes[0]
    assert isinstance(process, _UncertainTrackedProcess)
    process.uncertain = True
    control["crash_release"].set()

    assert _wait_until(lambda: supervisor.state() == "degraded", timeout=5.0)
    assert len(tracker.processes) == 1
    assert control["attempts"].value == 1
    assert supervisor.generation == old_generation
    assert supervisor.wait_ready(0.05) is False
    assert len(tracker.processes) == 1

    process.uncertain = False
    assert supervisor.wait_ready(10.0)
    assert supervisor.state() == "ready"
    assert supervisor.generation == old_generation + 1
    assert control["attempts"].value == 2
    assert tracker.max_live_workers == 1
    reply = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_state_execute_and_close_remain_responsive_during_process_start():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    gate = threading.Event()
    entered = threading.Event()

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        tracked = tracker.factory(ctx, target, args, name)

        class SlowStartProcess:
            def start(self) -> None:
                entered.set()
                assert gate.wait(timeout=5.0)
                tracked.start()

            def __getattr__(self, attribute: str) -> Any:
                return getattr(tracked, attribute)

        return SlowStartProcess()

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        shutdown_timeout_seconds=0.05,
        terminate_grace_seconds=0.05,
        kill_grace_seconds=0.05,
        process_factory=factory,
    )
    supervisor.start()
    assert entered.wait(timeout=10.0)
    assert supervisor.state() == "starting"
    reply = supervisor.execute(
        _make_job(1, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "failure"
    assert reply.code == "not_ready"

    started = time.monotonic()
    supervisor.close()
    assert time.monotonic() - started < 2.0
    assert supervisor.state() in {"closing", "degraded"}
    gate.set()
    assert _wait_until(lambda: supervisor.state() == "closed", timeout=5.0)
    assert _wait_until(lambda: not _live_worker_threads(), timeout=5.0)
    tracker.assert_clean()


def test_close_is_bounded_when_idle_worker_ignores_shutdown():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _StubbornTrackedProcess(
            inner, tracker, block_signals=name.endswith("-1")
        )

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_stubborn_ready_target,
        shutdown_timeout_seconds=0.05,
        terminate_grace_seconds=0.05,
        kill_grace_seconds=0.05,
        process_factory=factory,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    assert control["attempts"].value == 1

    started = time.monotonic()
    supervisor.close()
    assert time.monotonic() - started < 2.0
    assert supervisor.state() == "degraded"
    assert len(tracker.processes) == 1
    assert tracker.processes[0].is_alive()
    assert control["attempts"].value == 1

    control["stubborn_release"].set()
    assert _wait_until(lambda: supervisor.state() == "closed", timeout=5.0)
    assert _wait_until(lambda: not _live_worker_threads(), timeout=5.0)
    assert control["attempts"].value == 1
    tracker.assert_clean()


def test_startup_failure_retains_unexited_process_without_overlap():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _StubbornTrackedProcess(
            inner, tracker, block_signals=name.endswith("-1")
        )

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_stubborn_startup_failure_target,
        terminate_grace_seconds=0.05,
        kill_grace_seconds=0.05,
        process_factory=factory,
    )
    supervisor.start()
    assert _wait_until(lambda: supervisor.state() == "degraded", timeout=5.0)
    assert control["attempts"].value == 1
    assert len(tracker.processes) == 1
    assert tracker.processes[0].is_alive()
    assert supervisor.last_error_code == "network_error"

    control["stubborn_release"].set()
    assert _wait_until(lambda: not tracker.processes[0].is_alive(), timeout=5.0)
    assert _wait_until(lambda: supervisor._retiring_worker is None, timeout=5.0)
    clock.advance(1.0)
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == 2
    assert control["attempts"].value == 2
    assert tracker.max_live_workers == 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_close_is_bounded_when_worker_refuses_exit():
    control = _make_control(hang_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _StubbornTrackedProcess(
            inner, tracker, block_signals=name.endswith("-1")
        )

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_releasable_hang_target,
        shutdown_timeout_seconds=0.05,
        terminate_grace_seconds=0.05,
        kill_grace_seconds=0.05,
        process_factory=factory,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    thread, outcome = _execute_in_thread(
        supervisor,
        _make_job(old_generation, question="A", deadline_at=1010.0),
        1010.0,
    )
    assert control["job_received"].wait(timeout=10.0)
    clock.advance(11.0)
    reply = _recv_reply_or_raise(thread, outcome)
    assert reply.status == "timeout"
    assert _wait_until(lambda: supervisor.state() == "degraded", timeout=5.0)
    assert control["attempts"].value == 1
    assert len(tracker.processes) == 1
    assert tracker.processes[0].is_alive()

    started = time.monotonic()
    supervisor.close()
    assert time.monotonic() - started < 2.0
    assert supervisor.state() == "degraded"
    assert len(tracker.processes) == 1
    assert control["attempts"].value == 1
    started = time.monotonic()
    supervisor.close()
    assert time.monotonic() - started < 2.0
    assert len(tracker.processes) == 1

    control["stubborn_release"].set()
    assert _wait_until(lambda: supervisor.state() == "closed", timeout=5.0)
    assert _wait_until(lambda: not _live_worker_threads(), timeout=5.0)
    assert control["attempts"].value == 1
    tracker.assert_clean()


def test_hung_snapshot_probe_recovers_without_parent_driver(monkeypatch):
    import neo4j

    def forbidden_driver(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("parent process must not open a Neo4j driver")

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", forbidden_driver)
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_snapshot_probe_target,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    job_a = _make_job(
        old_generation,
        kind="probe",
        request_id="req_probe_hung",
        deadline_at=1010.0,
        snapshot_probe=True,
    )
    thread, outcome = _execute_in_thread(supervisor, job_a, 1010.0)
    assert control["job_received"].wait(timeout=10.0)
    clock.advance(11.0)

    reply_a = _recv_reply_or_raise(thread, outcome, timeout=5.0)

    assert reply_a.status == "timeout"
    assert reply_a.code == "timeout"
    assert supervisor.wait_ready(10.0)
    new_generation = supervisor.generation
    assert new_generation == old_generation + 1
    assert tracker.wait_until(
        lambda: len(tracker.processes) >= 2 and not tracker.processes[0].is_alive()
    )
    assert tracker.max_live_workers == 1

    job_b = _make_job(
        new_generation,
        kind="probe",
        request_id="req_probe_identity",
        deadline_at=clock() + 10.0,
        snapshot_probe=True,
    )
    reply_b = supervisor.execute(job_b, deadline_at=clock() + 10.0)

    assert reply_b.status == "result"
    assert reply_b.result is not None
    assert reply_b.result["documents"] == 2
    for key, value in _SNAPSHOT_PROBE_IDENTITY.items():
        assert reply_b.result[key] == value
    assert control["jobs_received"].value == 2
    assert control["attempts"].value == 2
    supervisor.close()
    tracker.assert_clean()


def test_oversize_result_failure_reaches_parent_and_recovers_without_timeout():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_oversize_result_target,
        frame_limit_bytes=512,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    job_a = _make_job(
        old_generation,
        question="A",
        request_id="req_big",
        deadline_at=1030.0,
    )
    thread, outcome = _execute_in_thread(supervisor, job_a, 1030.0)

    reply_a = _recv_reply_or_raise(thread, outcome, timeout=5.0)

    assert reply_a.status == "failure"
    assert reply_a.code == "frame_too_large"
    assert reply_a.result is None
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    assert tracker.max_live_workers == 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=1030.0),
        deadline_at=1030.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_partial_transport_frame_triggers_recv_bytes_recovery():
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        child_conn = args[0]
        generation = int(args[1])
        assert isinstance(child_conn, _SocketFramedConnection)
        process_conn = child_conn.reply_dup()
        inner = _ScriptedProcess(generation, process_conn, control)
        return _TrackedProcess(inner, tracker)

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        process_factory=factory,
        context=_SocketContext(),
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation

    reply_a = supervisor.execute(
        _make_job(old_generation, question="A", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )

    assert reply_a.status == "failure"
    assert reply_a.code == "protocol_error"
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    reply_b = supervisor.execute(
        _make_job(supervisor.generation, question="B", deadline_at=clock() + 30.0),
        deadline_at=clock() + 30.0,
    )
    assert reply_b.status == "result"
    assert control["b_executions"].value == 1
    supervisor.close()
    tracker.assert_clean()


def test_stubborn_process_result_stays_degraded_without_overlap():
    control = _make_control(hang_questions=("A",))
    tracker = _Tracker()
    clock = _FakeClock(1000.0)

    def factory(ctx: Any, target: Any, args: tuple[Any, ...], name: str) -> Any:
        inner = ctx.Process(target=target, args=args, name=name, daemon=True)
        return _StubbornTrackedProcess(
            inner, tracker, block_signals=name.endswith("-1")
        )

    supervisor = _make_supervisor(
        control=control,
        tracker=tracker,
        clock=clock,
        target=_releasable_hang_target,
        terminate_grace_seconds=0.05,
        kill_grace_seconds=0.05,
        process_factory=factory,
    )
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    old_generation = supervisor.generation
    job = _make_job(
        old_generation,
        question="A",
        deadline_at=clock() + 5.0,
    )
    thread, outcome = _execute_in_thread(supervisor, job, clock() + 5.0)
    assert control["job_received"].wait(timeout=10.0)
    clock.advance(6.0)
    reply = _recv_reply_or_raise(thread, outcome)
    assert reply.status == "timeout"
    assert _wait_until(lambda: supervisor.state() == "degraded")
    assert len(tracker.processes) == 1
    assert tracker.processes[0].is_alive()
    assert supervisor.generation == old_generation
    assert control["attempts"].value == 1
    assert supervisor.wait_ready(0.05) is False
    assert len(tracker.processes) == 1

    control["stubborn_release"].set()
    assert supervisor.wait_ready(10.0)
    assert supervisor.generation == old_generation + 1
    assert control["attempts"].value == 2
    assert tracker.max_live_workers == 1
    assert not tracker.processes[0].is_alive()
    reply_b = supervisor.execute(
        _make_job(
            supervisor.generation,
            question="B",
            deadline_at=clock() + 10.0,
        ),
        deadline_at=clock() + 10.0,
    )
    assert reply_b.status == "result"
    supervisor.close()
    tracker.assert_clean()


def test_close_before_start_and_graceful_idle_shutdown():
    from legal_scraper.research_agent.supervisor import WorkerSupervisor

    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    never_started = WorkerSupervisor(
        clock=clock,
        spawn_args=(control,),
        process_factory=tracker.factory,
    )
    never_started.close()
    never_started.close()
    assert never_started.state() == "closed"
    assert never_started.wait_ready(0.0) is False
    assert tracker.processes == []
    reply = never_started.execute(
        _make_job(1, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "failure"
    assert tracker.processes == []

    supervisor = _make_supervisor(control=control, tracker=tracker, clock=clock)
    supervisor.start()
    assert supervisor.wait_ready(10.0)
    generation = supervisor.generation
    reply = supervisor.execute(
        _make_job(generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert reply.status == "result"
    supervisor.close()
    assert supervisor.state() == "closed"
    assert control["shutdown_seen"].wait(timeout=2.0)
    process_count = len(tracker.processes)
    supervisor.close()
    assert len(tracker.processes) == process_count
    assert supervisor.wait_ready(0.05) is False
    after_close = supervisor.execute(
        _make_job(generation, question="B", deadline_at=clock() + 10.0),
        deadline_at=clock() + 10.0,
    )
    assert after_close.status == "failure"
    assert len(tracker.processes) == process_count
    tracker.assert_clean()


def test_default_worker_main_reports_missing_credentials_without_restart(monkeypatch):
    from legal_scraper.research_agent.supervisor import WorkerSupervisor

    monkeypatch.setenv("NEO4J_URI", "neo4j://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "unit-password")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_GO_MODEL", "unit-model")
    monkeypatch.delenv("LEGALQA_CHAT_RUNTIME", raising=False)
    control = _make_control()
    tracker = _Tracker()
    clock = _FakeClock(1000.0)
    supervisor = WorkerSupervisor(
        startup_timeout_seconds=10.0,
        clock=clock,
        process_factory=tracker.factory,
    )
    supervisor.start()

    assert supervisor.wait_ready(10.0) is False
    assert _wait_until(lambda: supervisor.state() == "degraded")
    assert supervisor.last_error_code == "missing_credentials"
    assert supervisor.generation == 1
    assert tracker.wait_until(
        lambda: len(tracker.processes) == 1 and not tracker.processes[0].is_alive()
    )
    assert len(tracker.processes) == 1
    assert control["attempts"].value == 0
    supervisor.close()
    tracker.assert_clean()
