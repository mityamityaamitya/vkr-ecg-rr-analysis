"""Проверка headless-запуска Streamlit: health и главная страница."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = CODE_ROOT / "app" / "app.py"

_PORT_PERMISSION_MARKERS = (
    "PermissionError",
    "Operation not permitted",
    "Address already in use",
    "Errno 1",
    "Errno 13",
    "Errno 48",
    "Errno 98",
)


def _free_port() -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        pytest.skip(f"среда запрещает открыть локальный порт: {exc}")


def _is_port_permission_error(output: str) -> bool:
    return any(marker in output for marker in _PORT_PERMISSION_MARKERS)


def _get(url: str, timeout: float = 2.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return int(response.status), response.read().decode("utf-8", errors="replace")


def _check_headless(tmp_path: Path, extra_args: list[str]) -> None:
    port = _free_port()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE_ROOT / "src")
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl")
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.headless",
        "true",
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
        *extra_args,
    ]
    process = subprocess.Popen(
        command,
        cwd=str(CODE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health_url = f"http://127.0.0.1:{port}/_stcore/health"
        root_url = f"http://127.0.0.1:{port}/"
        deadline = time.time() + 45.0
        health_status = None
        health_body = ""
        last_error: Exception | None = None
        while time.time() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                if _is_port_permission_error(output):
                    pytest.skip(
                        f"среда запрещает запуск локального сервера: {output.strip()}"
                    )
                raise AssertionError(
                    f"Streamlit завершился раньше времени (код {process.returncode}):\n{output}"
                )
            try:
                health_status, health_body = _get(health_url)
                if health_status == 200 and health_body.strip() == "ok":
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
            time.sleep(0.5)
        else:
            raise AssertionError(f"health не поднялся: {last_error!r}")
        assert health_status == 200
        assert health_body.strip() == "ok"
        root_status, root_body = _get(root_url, timeout=5.0)
        assert root_status == 200
        assert "streamlit" in root_body.lower()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_streamlit_headless_health_and_root(tmp_path):
    _check_headless(tmp_path, [])


def test_streamlit_headless_presentation_role(tmp_path):
    _check_headless(tmp_path, ["--", "--role", "presentation"])
