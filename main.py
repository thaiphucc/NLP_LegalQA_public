"""Launch the local LegalQA workspace with one command.

The launcher owns the pilot API, the demo chat API when requested, and the
Streamlit workspace. External chat APIs are never opened, probed, or stopped.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent
UI_SERVICE_NAME = "giao diện"
UI_HOST = "127.0.0.1"
UI_PORT = 8502
UI_URL = f"http://{UI_HOST}:{UI_PORT}"
PILOT_PORT = 8001
DEMO_CHAT_PORT = 8000
REQUEST_TIMEOUT_SECONDS = 1.0
STARTUP_DEADLINE_SECONDS = 30.0
READY_RETRY_SECONDS = 0.2
MONITOR_INTERVAL_SECONDS = 0.5
SHUTDOWN_WAIT_SECONDS = 5.0


@dataclass(frozen=True)
class _Service:
    name: str
    port: int
    module: str
    health_path: str
    expected_field: str
    expected_value: str


@dataclass
class _Child:
    name: str
    process: Any


PILOT_SERVICE = _Service(
    name="pilot API",
    port=PILOT_PORT,
    module="legal_scraper.pilot_api:app",
    health_path="/pilot/info",
    expected_field="default_mode",
    expected_value="fixed",
)
DEMO_CHAT_SERVICE = _Service(
    name="chat API mẫu",
    port=DEMO_CHAT_PORT,
    module="legal_scraper.api:app",
    health_path="/ready",
    expected_field="mode",
    expected_value="demo",
)


class _LaunchError(Exception):
    """Safe launcher error carrying only a service name and error type."""


class _ShutdownRequested(BaseException):
    """Raised from the SIGTERM handler so cleanup runs in ``finally``."""


def _raise_shutdown(signum: int, frame: Any) -> None:
    raise _ShutdownRequested()


def _install_sigterm_handler() -> tuple[bool, Any]:
    if not hasattr(signal, "SIGTERM"):
        return False, None
    try:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _raise_shutdown)
    except (ValueError, OSError):
        return False, None
    return True, previous


def _restore_sigterm_handler(installed: bool, previous: Any) -> None:
    if not installed:
        return
    try:
        signal.signal(signal.SIGTERM, previous)
    except (ValueError, OSError):
        pass


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((UI_HOST, port))
        except OSError:
            return False
    return True


def _base_child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHON_DOTENV_DISABLED"] = "1"
    return env


def _pilot_env() -> dict[str, str]:
    return _base_child_env()


def _demo_chat_env() -> dict[str, str]:
    env = _base_child_env()
    env["LEGALQA_DEMO"] = "1"
    return env


def _ui_env(*, demo: bool) -> dict[str, str]:
    env = _base_child_env()
    env["API_BASE"] = "http://127.0.0.1:8000"
    env["PILOT_API_BASE"] = "http://127.0.0.1:8001"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if demo:
        env["LEGALQA_DEMO"] = "1"
    else:
        env.pop("LEGALQA_DEMO", None)
    return env


def _uvicorn_command(module: str, port: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "uvicorn",
        module,
        "--host",
        UI_HOST,
        "--port",
        str(port),
    ]


def _streamlit_command() -> list[str]:
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "workspace.py",
        "--server.address",
        UI_HOST,
        "--server.port",
        str(UI_PORT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def _spawn(
    name: str,
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
) -> _Child:
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            shell=False,
        )
    except OSError as exc:
        raise _LaunchError(
            f"Không thể khởi động {name}: {type(exc).__name__}."
        ) from None
    return _Child(name=name, process=process)


def _wait_until_ready(
    children: list[_Child],
    service: _Service,
    session: requests.Session,
    deadline: float,
) -> None:
    url = f"http://{UI_HOST}:{service.port}{service.health_path}"
    last_error = "ConnectionError"
    while True:
        for child in children:
            return_code = child.process.poll()
            if return_code is not None:
                raise _LaunchError(
                    f"{child.name} đã thoát khi khởi động (mã {return_code})."
                )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _LaunchError(f"Khởi động {service.name} quá hạn ({last_error}).")
        try:
            response = session.get(
                url,
                timeout=REQUEST_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = type(exc).__name__
            sleep_for = min(
                READY_RETRY_SECONDS,
                max(0.0, deadline - time.monotonic()),
            )
            if sleep_for > 0:
                time.sleep(sleep_for)
            continue
        except requests.RequestException as exc:
            raise _LaunchError(
                f"Khởi động {service.name} thất bại: {type(exc).__name__}."
            ) from None

        if response.status_code != 200:
            raise _LaunchError(
                f"Khởi động {service.name} thất bại: HTTP {response.status_code}."
            )
        try:
            body = response.json()
        except ValueError:
            raise _LaunchError(
                f"Khởi động {service.name} thất bại: phản hồi không phải JSON."
            ) from None
        if (
            not isinstance(body, dict)
            or body.get(service.expected_field) != service.expected_value
        ):
            raise _LaunchError(
                f"Khởi động {service.name} thất bại: sai hợp đồng "
                f"({service.expected_field})."
            )
        return


def _cleanup(children: list[_Child]) -> None:
    for child in reversed(children):
        process = child.process
        try:
            if process.poll() is not None:
                continue
            process.terminate()
        except OSError:
            continue
        try:
            process.wait(timeout=SHUTDOWN_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait()
            except OSError:
                continue
        except OSError:
            continue


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy LegalQA cục bộ trong một lệnh.",
    )
    parser.add_argument(
        "--chat",
        choices=("demo", "external"),
        default="demo",
        help="Chế độ API chat: demo (mặc định) hoặc external.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print(f"Chế độ chat: {args.chat}")
    print(f"Giao diện: {UI_URL}")

    children: list[_Child] = []
    installed, previous = _install_sigterm_handler()
    exit_code = 1
    try:
        owned_ports = [
            (PILOT_SERVICE.name, PILOT_SERVICE.port),
            (UI_SERVICE_NAME, UI_PORT),
        ]
        if args.chat == "demo":
            owned_ports.insert(1, (DEMO_CHAT_SERVICE.name, DEMO_CHAT_SERVICE.port))
        for name, port in owned_ports:
            if not _port_available(port):
                raise _LaunchError(f"Cổng {port} đang bận ({name}).")

        children.append(
            _spawn(
                PILOT_SERVICE.name,
                _uvicorn_command(PILOT_SERVICE.module, PILOT_SERVICE.port),
                cwd=REPO_ROOT,
                env=_pilot_env(),
            )
        )
        if args.chat == "demo":
            children.append(
                _spawn(
                    DEMO_CHAT_SERVICE.name,
                    _uvicorn_command(DEMO_CHAT_SERVICE.module, DEMO_CHAT_SERVICE.port),
                    cwd=REPO_ROOT,
                    env=_demo_chat_env(),
                )
            )

        session = requests.Session()
        session.trust_env = False
        try:
            deadline = time.monotonic() + STARTUP_DEADLINE_SECONDS
            _wait_until_ready(children, PILOT_SERVICE, session, deadline)
            if args.chat == "demo":
                _wait_until_ready(children, DEMO_CHAT_SERVICE, session, deadline)
        finally:
            session.close()

        children.append(
            _spawn(
                UI_SERVICE_NAME,
                _streamlit_command(),
                cwd=REPO_ROOT / "streamlit_ui",
                env=_ui_env(demo=args.chat == "demo"),
            )
        )

        while True:
            for child in children:
                return_code = child.process.poll()
                if return_code is not None:
                    raise _LaunchError(
                        f"{child.name} đã thoát bất ngờ (mã {return_code})."
                    )
            time.sleep(MONITOR_INTERVAL_SECONDS)
    except (_ShutdownRequested, KeyboardInterrupt):
        exit_code = 0
    except _LaunchError as exc:
        print(str(exc), file=sys.stderr)
        exit_code = 1
    except Exception as exc:
        print(f"Lỗi khởi động: {type(exc).__name__}.", file=sys.stderr)
        exit_code = 1
    finally:
        _restore_sigterm_handler(installed, previous)
        _cleanup(children)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
