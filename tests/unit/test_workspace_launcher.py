"""Boundary-mocked tests for the one-command workspace launcher."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import requests


MAIN_PATH = Path(__file__).resolve().parents[2] / "main.py"


def _load_launcher() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "legalqa_workspace_launcher", MAIN_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


launcher = _load_launcher()


class FakeProcess:
    def __init__(self, command, *, events=None, **kwargs):
        self.command = command
        self.cwd = kwargs.get("cwd")
        self.env = kwargs.get("env")
        self.shell = kwargs.get("shell")
        self.events = events
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.wait_calls = []
        self.wait_timeout_once = False

    def poll(self):
        return self.returncode

    def terminate(self):
        if self.events is not None:
            self.events.append(("terminate", self))
        self.terminated = True

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.wait_timeout_once and timeout is not None:
            self.wait_timeout_once = False
            raise subprocess.TimeoutExpired(self.command, timeout)
        self.returncode = 0
        return 0

    def kill(self):
        if self.events is not None:
            self.events.append(("kill", self))
        self.killed = True
        self.returncode = -9


class FakeResponse:
    def __init__(self, payload=None, status_code=200, json_error=False):
        self._payload = payload
        self.status_code = status_code
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("SECRET_JSON_ERROR")
        return self._payload


class FakeSession:
    def __init__(self, responder, calls, closed, trust_env_flag):
        self.trust_env = True
        self._responder = responder
        self._calls = calls
        self._closed = closed
        self._trust_env_flag = trust_env_flag

    def get(self, url, **kwargs):
        self._trust_env_flag.append(self.trust_env)
        self._calls.append((url, kwargs))
        return self._responder(url, kwargs)

    def close(self):
        self._closed.append(True)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class Harness:
    def __init__(
        self,
        monkeypatch,
        *,
        busy_ports=(),
        responder=None,
        behaviors=None,
        sleep_mode="keyboard",
    ):
        self.launcher = launcher
        self.clock = FakeClock()
        self.bound_ports = []
        self.events = []
        self.processes = []
        self.http_calls = []
        self.sessions_closed = []
        self.trust_env_flags = []

        busy = set(busy_ports)
        bound_ports = self.bound_ports

        def fake_socket(family, type_):
            class Socket:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def bind(self, address):
                    bound_ports.append(address)
                    if address[1] in busy:
                        raise OSError("busy")

            return Socket()

        monkeypatch.setattr(launcher.socket, "socket", fake_socket)

        pending = list(behaviors or [])

        def fake_popen(command, **kwargs):
            config = pending.pop(0) if pending else {}
            process = FakeProcess(command, events=self.events, **kwargs)
            for attribute, value in config.items():
                setattr(process, attribute, value)
            self.processes.append(process)
            return process

        monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)

        self.responder = responder or self._default_responder

        def fake_session():
            return FakeSession(
                self.responder,
                self.http_calls,
                self.sessions_closed,
                self.trust_env_flags,
            )

        monkeypatch.setattr(launcher.requests, "Session", fake_session)
        monkeypatch.setattr(launcher.time, "monotonic", self.clock.monotonic)

        if sleep_mode == "keyboard":

            def fake_sleep(seconds):
                self.clock.sleeps.append(seconds)
                raise KeyboardInterrupt()

        elif sleep_mode == "shutdown":

            def fake_sleep(seconds):
                self.clock.sleeps.append(seconds)
                raise launcher._ShutdownRequested()

        else:
            fake_sleep = self.clock.sleep

        monkeypatch.setattr(launcher.time, "sleep", fake_sleep)

    @staticmethod
    def _default_responder(url, _kwargs):
        if url.endswith("/pilot/info"):
            return FakeResponse({"default_mode": "fixed"})
        if url.endswith("/ready"):
            return FakeResponse({"mode": "demo"})
        raise AssertionError(url)

    def run(self, argv=None):
        return launcher.main(argv)


@pytest.fixture
def build_harness(monkeypatch):
    def build(**kwargs):
        return Harness(monkeypatch, **kwargs)

    return build


@pytest.mark.parametrize(
    ("busy_port", "service_name"),
    [
        (launcher.PILOT_PORT, "pilot API"),
        (launcher.DEMO_CHAT_PORT, "chat API mẫu"),
        (launcher.UI_PORT, "giao diện"),
    ],
)
def test_busy_owned_port_exits_one_without_starting_children(
    build_harness, capsys, busy_port, service_name
) -> None:
    harness = build_harness(busy_ports={busy_port})

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    assert exit_code == 1
    assert harness.processes == []
    assert not harness.http_calls
    assert str(busy_port) in err
    assert service_name in err
    assert "bận" in err
    assert "demo" in out
    assert "http://127.0.0.1:8502" in out


def test_wrong_demo_mode_fails_contract_without_leaking_body_or_env(
    build_harness, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("PILOT_ALIASES_PATH", "SECRET_ALIAS_PATH")

    def responder(url, _kwargs):
        if url.endswith("/pilot/info"):
            return FakeResponse({"default_mode": "fixed", "note": "SECRET_PILOT"})
        if url.endswith("/ready"):
            return FakeResponse({"mode": "real", "secret": "SECRET_DEMO_BODY"})
        raise AssertionError(url)

    harness = build_harness(responder=responder)

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    combined = out + err
    assert exit_code == 1
    assert "chat API mẫu" in err
    assert "sai hợp đồng" in err
    assert "mode" in err
    assert "SECRET_DEMO_BODY" not in combined
    assert "SECRET_PILOT" not in combined
    assert "SECRET_ALIAS_PATH" not in combined
    assert len(harness.processes) == 2
    assert all(process.terminated for process in harness.processes)
    assert all(process.wait_calls == [5.0] for process in harness.processes)
    assert harness.sessions_closed == [True]


def test_startup_timeout_uses_fake_clock_and_cleans_started_children(
    build_harness, capsys
) -> None:
    def responder(url, _kwargs):
        raise requests.ConnectionError("SECRET_CONNECTION_DETAIL")

    harness = build_harness(responder=responder, sleep_mode="normal")

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    combined = out + err
    assert exit_code == 1
    assert "pilot API" in err
    assert "quá hạn" in err
    assert "ConnectionError" in err
    assert "SECRET_CONNECTION_DETAIL" not in combined
    assert "demo" in out
    assert "http://127.0.0.1:8502" in out
    assert len(harness.processes) == 2
    assert all(process.terminated for process in harness.processes)
    assert all(process.wait_calls == [5.0] for process in harness.processes)
    assert harness.clock.sleeps
    assert all(sleep <= 0.2 for sleep in harness.clock.sleeps)
    assert harness.clock.now <= 30.2
    assert harness.sessions_closed == [True]
    assert harness.trust_env_flags == [False] * len(harness.http_calls)
    assert len(harness.http_calls) > 1
    url, kwargs = harness.http_calls[0]
    assert url == "http://127.0.0.1:8001/pilot/info"
    assert kwargs["timeout"] == 1.0
    assert kwargs["allow_redirects"] is False


def test_second_child_exit_reports_name_and_cleans_pilot(build_harness, capsys) -> None:
    harness = build_harness(behaviors=[{}, {"returncode": 2}])

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    assert exit_code == 1
    assert "chat API mẫu" in err
    assert "mã 2" in err
    assert "SECRET" not in out + err
    assert len(harness.processes) == 2
    pilot, chat = harness.processes
    assert pilot.terminated
    assert pilot.wait_calls == [5.0]
    assert not chat.terminated
    assert chat.wait_calls == []


def test_unexpected_runtime_exit_cleans_remaining_children(
    build_harness, capsys
) -> None:
    harness = build_harness(behaviors=[{}, {}, {"returncode": 7}])

    exit_code = harness.run(["--chat", "demo"])

    _out, err = capsys.readouterr()
    assert exit_code == 1
    assert "giao diện" in err
    assert "mã 7" in err
    assert len(harness.processes) == 3
    ui = harness.processes[2]
    assert not ui.terminated
    assert ui.wait_calls == []
    terminated = [process for kind, process in harness.events if kind == "terminate"]
    assert terminated == [harness.processes[1], harness.processes[0]]


def test_keyboard_interrupt_returns_zero_and_cleans_in_reverse(
    build_harness, capsys
) -> None:
    harness = build_harness(
        behaviors=[{}, {}, {"wait_timeout_once": True}],
        sleep_mode="keyboard",
    )

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    assert exit_code == 0
    assert err == ""
    assert "demo" in out
    assert "http://127.0.0.1:8502" in out
    pilot, chat_api, ui = harness.processes
    assert ui.terminated
    assert ui.killed
    assert ui.wait_calls == [5.0, None]
    assert chat_api.terminated
    assert not chat_api.killed
    assert chat_api.wait_calls == [5.0]
    assert pilot.terminated
    assert not pilot.killed
    assert pilot.wait_calls == [5.0]
    terminated = [process for kind, process in harness.events if kind == "terminate"]
    assert terminated == [ui, chat_api, pilot]
    assert harness.sessions_closed == [True]
    assert chat_api.env["PYTHON_DOTENV_DISABLED"] == "1"
    assert chat_api.env["LEGALQA_DEMO"] == "1"
    assert ui.env["LEGALQA_DEMO"] == "1"


def test_sigterm_shutdown_request_returns_zero_and_cleans_children(
    build_harness, capsys
) -> None:
    harness = build_harness(sleep_mode="shutdown")

    exit_code = harness.run(["--chat", "demo"])

    out, err = capsys.readouterr()
    assert exit_code == 0
    assert err == ""
    assert "demo" in out
    assert len(harness.processes) == 3
    assert all(process.terminated for process in harness.processes)
    assert all(process.wait_calls == [5.0] for process in harness.processes)


def test_external_mode_ignores_port_8000_and_strips_demo_flag_from_ui(
    build_harness, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("LEGALQA_DEMO", "1")
    monkeypatch.setenv("PILOT_ALIASES_PATH", "")
    harness = build_harness(busy_ports={launcher.DEMO_CHAT_PORT})

    exit_code = harness.run(["--chat", "external"])

    out, err = capsys.readouterr()
    assert exit_code == 0
    assert err == ""
    assert "external" in out
    assert "http://127.0.0.1:8502" in out
    assert len(harness.processes) == 2
    assert all(address[1] != launcher.DEMO_CHAT_PORT for address in harness.bound_ports)
    assert all(url.endswith("/pilot/info") for url, _kwargs in harness.http_calls)
    assert not any(url.endswith("/ready") for url, _kwargs in harness.http_calls)
    pilot, ui = harness.processes
    assert pilot.command[:5] == [
        sys.executable,
        "-m",
        "uvicorn",
        "legal_scraper.pilot_api:app",
        "--host",
    ]
    assert pilot.command[-2:] == ["--port", "8001"]
    assert pilot.cwd == launcher.REPO_ROOT
    assert pilot.env["PYTHON_DOTENV_DISABLED"] == "1"
    assert pilot.env["PILOT_ALIASES_PATH"] == ""
    assert pilot.env["LEGALQA_DEMO"] == "1"
    assert "LEGALQA_DEMO" not in ui.env
    assert ui.env["API_BASE"] == "http://127.0.0.1:8000"
    assert ui.env["PILOT_API_BASE"] == "http://127.0.0.1:8001"
    assert ui.env["NO_PROXY"] == "127.0.0.1,localhost"
    assert ui.env["no_proxy"] == "127.0.0.1,localhost"
    assert ui.env["PYTHON_DOTENV_DISABLED"] == "1"
    assert ui.command[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert "workspace.py" in ui.command
    assert "--server.address" in ui.command
    assert "127.0.0.1" in ui.command
    assert "--server.port" in ui.command
    assert "8502" in ui.command
    assert "--server.headless" in ui.command
    assert "true" in ui.command
    assert "--browser.gatherUsageStats" in ui.command
    assert "false" in ui.command
    assert "--reload" not in ui.command
    assert ui.cwd == launcher.REPO_ROOT / "streamlit_ui"
    assert os.environ["LEGALQA_DEMO"] == "1"
    assert pilot.terminated
    assert ui.terminated
    assert pilot.wait_calls == [5.0]
    assert ui.wait_calls == [5.0]
