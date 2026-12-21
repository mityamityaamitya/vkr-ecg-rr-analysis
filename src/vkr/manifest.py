"""Манифест завершённости этапа."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGES = [
    "wfdb",
    "neurokit2",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "pytest",
    "ruff",
    "mypy",
]


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def collect_versions() -> dict[str, str | None]:
    """Версии Python, uv и основных библиотек."""
    uv = shutil.which("uv")
    uv_version = None
    if uv:
        result = subprocess.run([uv, "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            uv_version = result.stdout.strip()
    return {
        "python": platform.python_version(),
        "uv": uv_version,
        **{package: _version(package) for package in PACKAGES},
    }


def git_head(cwd: Path | None = None) -> str | None:
    """Текущий HEAD репозитория или None вне git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def dir_size(path: Path) -> int:
    """Суммарный размер файлов в каталоге, байт."""
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def data_volume(
    *,
    records: int | None = None,
    segments: int | None = None,
    windows: int | None = None,
    results_dir: Path | None = None,
    data_dir: Path = Path("../data"),
) -> dict[str, Any]:
    """Объём данных и результатов для манифеста."""
    return {
        "records": records,
        "segments": segments,
        "windows": windows,
        "data_bytes": dir_size(data_dir),
        "results_bytes": dir_size(results_dir) if results_dir is not None else None,
    }


def write_manifest(
    results_dir: Path,
    *,
    run_id: str,
    action: str,
    mode: str,
    config: dict[str, Any],
    config_sha256: str,
    checks: dict[str, Any],
    data_volume: dict[str, Any],
    started_at: str,
    rejection_mode: str = "v2_ecg",
    requested_rejection_mode: str | None = None,
    threshold: float | None = None,
    ppg_mode: str | None = None,
    detectors: list[str] | None = None,
    version: str | None = None,
    counters: dict[str, Any] | None = None,
    results_path: Path | None = None,
    stage: str | None = None,
) -> Path:
    """Атомарно записывает manifest.json после успешного завершения этапа."""
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "action": action,
        "mode": mode,
        "rejection_mode": rejection_mode,
        "config": config,
        "config_sha256": config_sha256,
        "git_head": git_head(),
        "versions": collect_versions(),
        "seed": config.get("seed"),
        "data_volume": data_volume,
        "checks": checks,
        "status": "ok",
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    if requested_rejection_mode is not None:
        manifest["requested_rejection_mode"] = requested_rejection_mode
    if threshold is not None:
        manifest["threshold"] = threshold
    if ppg_mode is not None:
        manifest["ppg_mode"] = ppg_mode
    if detectors is not None:
        manifest["detectors"] = detectors
    if version is not None:
        manifest["version"] = version
    if counters is not None:
        manifest["counters"] = counters
    if stage is not None:
        manifest["stage"] = stage
    if results_path is not None:
        manifest["results_dir"] = str(results_path)
    path = results_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    return path


def write_summary_manifest(
    results_dir: Path,
    *,
    run_id: str,
    stage: str,
    stage_manifest_path: Path,
    stage_manifest: dict[str, Any],
) -> Path:
    """Обновляет сводный manifest.json со ссылками на манифесты этапов.

    Верхний уровень повторяет последний успешный этап, а ``stages`` хранит
    ссылки и статусы всех завершённых этапов. Пишется только после успеха.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "manifest.json"
    previous: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, dict):
                previous = loaded
        except OSError, json.JSONDecodeError:
            previous = {}
    stages = previous.get("stages")
    if not isinstance(stages, dict):
        stages = {}
    stages[stage] = {
        "manifest": str(stage_manifest_path),
        "status": stage_manifest.get("status"),
        "action": stage_manifest.get("action"),
        "rejection_mode": stage_manifest.get("rejection_mode"),
        "requested_rejection_mode": stage_manifest.get("requested_rejection_mode"),
        "threshold": stage_manifest.get("threshold"),
        "ppg_mode": stage_manifest.get("ppg_mode"),
        "detectors": stage_manifest.get("detectors"),
        "version": stage_manifest.get("version"),
        "counters": stage_manifest.get("counters"),
        "config_sha256": stage_manifest.get("config_sha256"),
        "started_at": stage_manifest.get("started_at"),
        "finished_at": stage_manifest.get("finished_at"),
        "results_dir": stage_manifest.get("results_dir"),
    }
    summary = dict(stage_manifest)
    summary.update(
        {
            "run_id": run_id,
            "stages": stages,
            "last_stage": stage,
            "stage_manifest": str(stage_manifest_path),
        }
    )
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    return path
