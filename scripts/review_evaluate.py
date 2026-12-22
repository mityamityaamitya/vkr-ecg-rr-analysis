#!/usr/bin/env python3
"""Воспроизводимый расчёт этапа 3 по проверенным ручным меткам.

Читает замороженную конфигурацию из results/next/<frozen_run>/ (frozen_config.json,
frozen_params.json, manifest.json), проверяет её, получает пики и решения по
каждому RR замороженным алгоритмом (основной детектор primary_detector, второй
детектор — для признаков разногласия) и оценивает их по проверенным меткам
через vkr.review.evaluate_review. Результат пишется в отдельный каталог
results/next/<run_id>/ и не перезаписывает завершённые прогоны.

Пример:
    PYTHONPATH=src python scripts/review_evaluate.py \
        --frozen-run-dir results/next/20261221-audit \
        --review-dir results/v2/20261219-v2/evaluation/review_set \
        --run-id 20261221-review
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr import decision, detection, ppg, rejection  # noqa: E402
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.manifest import collect_versions, git_head  # noqa: E402
from vkr.next_eval import sha256_file, write_json  # noqa: E402
from vkr.review import (  # noqa: E402
    accepted_peaks_from_decisions,
    evaluate_review,
    label_coverage,
    load_labels,
    load_signals,
    load_windows,
    write_proposals,
)
from vkr.review_session import verify_resolution_set  # noqa: E402

DEFAULT_FROZEN_RUN_DIR = ROOT / "results/next/20261221-audit"
DEFAULT_REVIEW_DIR = ROOT / "results/v2/20261219-v2/evaluation/review_set"
DEFAULT_RESULTS_ROOT = ROOT / "results/next"


def _input_rel(path: Path | str) -> str:
    """Путь входа относительно корня code; вне code — без длинных ../.."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return f"external/{resolved.parent.name}/{resolved.name}"


def _output_rel(out_dir: Path | str, path: Path | str) -> str:
    """Путь результата относительно каталога прогона out_dir."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path(out_dir).resolve()))
    except ValueError:
        return resolved.name


def _relative_token(token: str) -> str:
    root = str(ROOT)
    parent = str(ROOT.parent)
    if token == root:
        return "."
    if token == parent:
        return ".."
    if os.path.isabs(token):
        return _input_rel(token)
    return token


def _relative_command(argv: Sequence[str]) -> list[str]:
    out: list[str] = []
    for idx, token in enumerate(argv):
        if idx == 0:
            out.append(_relative_token(token))
            continue
        if token.startswith("--") and "=" in token:
            key, value = token.split("=", 1)
            out.append(f"{key}={_relative_token(value)}")
        else:
            out.append(_relative_token(token))
    return out


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path} должен содержать JSON-объект")
    return payload


def validate_frozen_run(frozen_run_dir: Path | str) -> dict[str, Any]:
    """Проверяет frozen_config.json по frozen_params.json и манифесту."""
    frozen_run_dir = Path(frozen_run_dir)
    result: dict[str, Any] = {
        "ok": False,
        "reason": None,
        "frozen_config": None,
        "frozen_params": None,
        "manifest": None,
        "paths": {},
    }
    required = {
        "frozen_config": frozen_run_dir / "frozen_config.json",
        "frozen_params": frozen_run_dir / "frozen_params.json",
        "manifest": frozen_run_dir / "manifest.json",
    }
    for path in required.values():
        if not path.exists():
            result["reason"] = f"нет файла {_input_rel(path)}"
            return result
    try:
        frozen_config = _load_json(required["frozen_config"])
        frozen_params = _load_json(required["frozen_params"])
        manifest = _load_json(required["manifest"])
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result["reason"] = f"не удалось прочитать замороженные файлы: {exc}"
        return result
    result["frozen_config"] = frozen_config
    result["frozen_params"] = frozen_params
    result["manifest"] = manifest
    result["paths"] = {name: _input_rel(path) for name, path in required.items()}
    try:
        digest = sha256_file(required["frozen_config"])
        if frozen_params.get("execution_config") != required["frozen_config"].name:
            raise ValueError(
                "frozen_params.execution_config не указывает на frozen_config.json"
            )
        if frozen_params.get("execution_sha256") != digest:
            raise ValueError("SHA-256 frozen_config.json не совпадает с frozen_params")
        if manifest.get("execution_config") != frozen_params.get("execution_config"):
            raise ValueError("manifest.execution_config не совпадает с frozen_params")
        if manifest.get("execution_sha256") != digest:
            raise ValueError("SHA-256 frozen_config.json не совпадает с манифестом")
        if manifest.get("status") != "ok":
            raise ValueError(f"статус прогона {manifest.get('status')!r} != 'ok'")
        selected = frozen_params.get("selected")
        if not isinstance(selected, dict):
            raise ValueError("в frozen_params нет selected")
        for field in ("threshold", "mode", "method"):
            if selected.get(field) != frozen_params.get(f"selected_{field}"):
                raise ValueError(
                    f"frozen_params selected_{field} не совпадает с selected"
                )
        if manifest.get("frozen_threshold") != frozen_params.get("selected_threshold"):
            raise ValueError("manifest.frozen_threshold не совпадает с frozen_params")
        if manifest.get("frozen_mode") != frozen_params.get("selected_mode"):
            raise ValueError("manifest.frozen_mode не совпадает с frozen_params")
        if manifest.get("frozen_method") != frozen_params.get("selected_method"):
            raise ValueError("manifest.frozen_method не совпадает с frozen_params")
        if manifest.get("frozen_selected") != selected:
            raise ValueError("manifest.frozen_selected не совпадает с frozen_params")
        if manifest.get("threshold") != frozen_params.get("selected_threshold"):
            raise ValueError("manifest.threshold не совпадает с frozen_params")
        mode = str(frozen_params.get("selected_mode"))
        method = str(frozen_params.get("selected_method"))
        threshold = float(frozen_params.get("selected_threshold"))
        if frozen_config.get("primary_detector") != method:
            raise ValueError(
                "primary_detector в frozen_config не совпадает с выбранным методом"
            )
        if method not in frozen_config.get("detectors", []):
            raise ValueError("выбранный детектор отсутствует в detectors")
        if frozen_config.get("rejection_mode") != mode:
            raise ValueError(
                "rejection_mode в frozen_config не совпадает с выбранным режимом"
            )
        if frozen_config.get("ppg_mode") != frozen_params.get("ppg_mode"):
            raise ValueError("ppg_mode в frozen_config не совпадает с frozen_params")
        if frozen_config.get("rejection_v2") != frozen_params.get("rejection_v2"):
            raise ValueError(
                "rejection_v2 в frozen_config не совпадает с frozen_params"
            )
        if rejection.mode_threshold(frozen_config, mode) != threshold:
            raise ValueError("порог frozen_config не совпадает с selected_threshold")
        for field in ("seed", "tolerance_ms", "detectors"):
            if frozen_config.get(field) != frozen_params.get(field):
                raise ValueError(
                    f"{field} в frozen_config не совпадает с frozen_params"
                )
        for field in ("seed", "detectors"):
            if manifest.get(field) != frozen_params.get(field):
                raise ValueError(f"{field} в манифесте не совпадает с frozen_params")
        if manifest.get("rejection_mode") != frozen_config.get("rejection_mode"):
            raise ValueError("rejection_mode в манифесте не совпадает с frozen_config")
        if manifest.get("ppg_mode") != frozen_config.get("ppg_mode"):
            raise ValueError("ppg_mode в манифесте не совпадает с frozen_config")
        if manifest.get("config_sha256") != frozen_params.get("config_sha256"):
            raise ValueError("config_sha256 в манифесте не совпадает с frozen_params")
        if manifest.get("protocol_sha256") != frozen_params.get("protocol_sha256"):
            raise ValueError("protocol_sha256 в манифесте не совпадает с frozen_params")
        for field in (
            "threshold_grid",
            "context_s",
            "seconds",
            "rates",
            "levels",
            "sources",
        ):
            if frozen_config.get(field) != frozen_params.get(field):
                raise ValueError(
                    f"{field} в frozen_config не совпадает с frozen_params"
                )
        config_rel = frozen_params.get("config")
        config_path: Path | None = None
        if config_rel:
            config_path = Path(str(config_rel))
            if not config_path.is_absolute():
                config_path = ROOT / config_path
            if not config_path.exists():
                raise ValueError(f"нет файла {config_rel}")
            if sha256_file(config_path) != frozen_params.get("config_sha256"):
                raise ValueError(
                    "SHA-256 configs/next.json не совпадает с frozen_params"
                )
        protocol_rel = frozen_params.get("protocol")
        if isinstance(protocol_rel, dict):
            if frozen_config.get("protocol") != protocol_rel:
                raise ValueError(
                    "protocol в frozen_config не совпадает с frozen_params"
                )
        elif protocol_rel:
            # В frozen_params.protocol хранится путь к протоколу, а в
            # frozen_config.protocol — его параметры. Проверяем файл и
            # сверяем параметры с configs/next.json.
            protocol_path = Path(str(protocol_rel))
            if not protocol_path.is_absolute():
                protocol_path = ROOT / protocol_path
            if not protocol_path.exists():
                raise ValueError(f"нет файла {protocol_rel}")
            if sha256_file(protocol_path) != frozen_params.get("protocol_sha256"):
                raise ValueError("SHA-256 протокола не совпадает с frozen_params")
            if config_path is not None:
                config_payload = _load_json(config_path)
                if frozen_config.get("protocol") != config_payload.get("protocol"):
                    raise ValueError(
                        "protocol в frozen_config не совпадает с configs/next.json"
                    )
    except (OSError, ValueError, TypeError) as exc:
        result["reason"] = str(exc)
        return result
    result["ok"] = True
    return result


def _decisions_for_peaks(
    x: np.ndarray,
    peaks: Sequence[int],
    fs: int,
    mode: str,
    config: Mapping[str, Any],
    params: Mapping[str, Any],
    threshold: float,
    other_peaks: np.ndarray | None,
) -> tuple[str, ...]:
    """Решения accept/review/reject для каждой пары соседних пиков."""
    peak_values = tuple(int(p) for p in peaks)
    if len(peak_values) < 2:
        return ()
    canonical = rejection.resolve_rejection_mode(mode)
    peak_array = np.asarray(peak_values, dtype=int)
    if canonical == "legacy":
        values, _ = rejection.assess(x, peak_array, fs, False)
        decisions: list[str] = []
        for i in range(len(peak_values) - 1):
            score = float(min(values[i], values[i + 1]))
            label = decision.decide_for_mode(
                (), score, params, mode="legacy", threshold=threshold
            ).label
            decisions.append(str(label))
        return tuple(decisions)
    ppg_ok = False
    if canonical in ("v2_ppg", "v2_auto"):
        ppg_ok = ppg.ppg_quality_ok(x, fs, dict(config))
    results = rejection.assess_intervals_for_mode(
        x,
        peak_array,
        fs,
        canonical,
        dict(config),
        ppg_ok=ppg_ok,
        other_peaks=other_peaks,
    )
    by_pair = {
        (int(item.start), int(item.end)): str(item.decision.label) for item in results
    }
    decisions = []
    for a, b in zip(peak_values, peak_values[1:]):
        label = by_pair.get((a, b))
        if label is None:
            # Пара отсутствует в основном пайплайне (NaN, край окна, разрыв):
            # это пропуск/разрыв, а не решение review.
            decisions.append("gap")
        else:
            decisions.append(label)
    return tuple(decisions)


def build_frozen_proposals(
    frozen_config: Mapping[str, Any],
    windows: Mapping[str, Mapping[str, Any]],
    signals: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Пики и решения по каждому RR замороженным алгоритмом для всех окон."""
    primary = str(frozen_config["primary_detector"])
    detectors = list(frozen_config.get("detectors", []))
    other = "xqrs" if primary != "xqrs" else "neurokit"
    if other not in detectors and len(detectors) > 1:
        other = next((d for d in detectors if d != primary), other)
    mode = str(frozen_config["rejection_mode"])
    config = dict(frozen_config)
    params = rejection_params(config)
    threshold = rejection.mode_threshold(config, mode)
    method = primary
    proposals: dict[str, dict[str, dict[str, Any]]] = {}
    for window_id in sorted(windows):
        if window_id not in signals:
            raise ValueError(f"нет сигнала для окна {window_id}")
        fs = int(windows[window_id]["fs"])
        ecg = np.asarray(signals[window_id]["ecg"], dtype=float)
        ppg_signal = signals[window_id].get("ppg")
        if ppg_signal is not None:
            x = np.column_stack([ecg, np.asarray(ppg_signal, dtype=float)])
        else:
            x = ecg[:, None]
        peaks = np.asarray(detection.detect(ecg, fs, primary), dtype=int)
        other_peaks = np.asarray(detection.detect(ecg, fs, other), dtype=int)
        decisions = _decisions_for_peaks(
            x, peaks, fs, mode, config, params, threshold, other_peaks
        )
        peak_tuple = tuple(int(p) for p in peaks)
        accepted = accepted_peaks_from_decisions(peak_tuple, decisions)
        proposals[window_id] = {
            method: {
                "peaks": peak_tuple,
                "accepted": accepted,
                "decisions": decisions,
                "has_decisions": True,
            }
        }
    return proposals


def _review_paths(review_dir: Path) -> dict[str, Path]:
    """Пути набора: плоский review_set или слепая копия prepare-blind."""
    if (review_dir / "windows.csv").exists():
        return {
            "windows": review_dir / "windows.csv",
            "signals": review_dir / "signals.npz",
            "key": review_dir / "key.csv",
            "labels_resolved": review_dir / "labels_resolved.csv",
            "labels_template": review_dir / "labels_template.csv",
            "labels1": review_dir / "labels_reviewer1.csv",
            "labels2": review_dir / "labels_reviewer2.csv",
            "discrepancies": review_dir / "discrepancies.json",
        }
    if (review_dir / "blind" / "windows.csv").exists():
        return {
            "windows": review_dir / "blind" / "windows.csv",
            "signals": review_dir / "blind" / "signals.npz",
            "key": review_dir / "private" / "key.csv",
            "labels_resolved": review_dir / "labels_resolved.csv",
            "labels_template": (
                review_dir / "reviewers" / "reviewer1" / "labels_template.csv"
            ),
            "labels1": review_dir / "reviewers" / "reviewer1" / "labels.csv",
            "labels2": review_dir / "reviewers" / "reviewer2" / "labels.csv",
            "discrepancies": review_dir / "discrepancies.json",
        }
    raise ValueError(
        f"нет windows.csv в {_input_rel(review_dir)} или {_input_rel(review_dir / 'blind')}"
    )


def _default_labels_path(review_dir: Path, paths: Mapping[str, Path]) -> Path:
    resolved = paths["labels_resolved"]
    if resolved.exists():
        return resolved
    template = paths["labels_template"]
    if template.exists():
        return template
    raise ValueError(
        f"нет labels_resolved.csv в {_input_rel(review_dir)}; "
        "согласуйте рецензентов или укажите --labels явно"
    )


def _prepare_out_dir(out_dir: Path, *, force: bool) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and not force:
        manifest_path = out_dir / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"Каталог {_input_rel(out_dir)} содержит битый manifest.json: {exc}"
                ) from exc
            if not isinstance(manifest, dict):
                raise SystemExit(
                    f"Каталог {_input_rel(out_dir)} содержит некорректный manifest.json"
                )
            raise SystemExit(
                f"Каталог {_input_rel(out_dir)} уже содержит manifest.json "
                f"(status={manifest.get('status')!r}); перезапись существующего "
                "расчёта запрещена. Укажите новый --run-id или --force."
            )
        if any(out_dir.iterdir()):
            raise SystemExit(
                f"Каталог {_input_rel(out_dir)} не пуст. Укажите новый --run-id или --force."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _input_checksums(paths: Mapping[str, Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in paths.values():
        if path.exists():
            out[_input_rel(path)] = sha256_file(path)
    return out


def _root_path(value: str | Path) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT / path
    return path


def _frozen_input_paths(
    frozen_run_dir: Path, frozen_params: Mapping[str, Any] | None
) -> dict[str, Path]:
    paths: dict[str, Path] = {
        "frozen_config": frozen_run_dir / "frozen_config.json",
        "frozen_params": frozen_run_dir / "frozen_params.json",
        "frozen_manifest": frozen_run_dir / "manifest.json",
    }
    if isinstance(frozen_params, Mapping):
        for key, name in (("config", "config"), ("protocol", "protocol")):
            value = frozen_params.get(key)
            if value and not isinstance(value, Mapping):
                paths[name] = _root_path(value)
    return paths


def _frozen_meta(
    frozen_run_dir: Path,
    frozen_config: Mapping[str, Any],
    frozen_params: Mapping[str, Any],
) -> dict[str, Any]:
    primary = str(frozen_config.get("primary_detector", ""))
    other = "xqrs" if primary != "xqrs" else "neurokit"
    return {
        "run_dir": _input_rel(frozen_run_dir),
        "config": _input_rel(frozen_run_dir / "frozen_config.json"),
        "params": _input_rel(frozen_run_dir / "frozen_params.json"),
        "manifest": _input_rel(frozen_run_dir / "manifest.json"),
        "execution_sha256": frozen_params.get("execution_sha256"),
        "selected": frozen_params.get("selected"),
        "selected_threshold": frozen_params.get("selected_threshold"),
        "selected_mode": frozen_params.get("selected_mode"),
        "selected_method": frozen_params.get("selected_method"),
        "primary_detector": primary,
        "other_detector": other,
        "rejection_mode": frozen_config.get("rejection_mode"),
        "ppg_mode": frozen_config.get("ppg_mode"),
        "tolerance_ms": frozen_config.get("tolerance_ms"),
        "seed": frozen_config.get("seed"),
    }


def _params_meta(frozen_config: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(frozen_config.get("rejection_mode"))
    effective = rejection.mode_threshold(dict(frozen_config), mode)
    return {
        "primary_detector": frozen_config.get("primary_detector"),
        "detectors": frozen_config.get("detectors"),
        "rejection_mode": frozen_config.get("rejection_mode"),
        "ppg_mode": frozen_config.get("ppg_mode"),
        "threshold": effective,
        "effective_threshold": effective,
        "legacy_threshold": frozen_config.get("threshold"),
        "rejection_v2": frozen_config.get("rejection_v2"),
        "tolerance_ms": frozen_config.get("tolerance_ms"),
        "seed": frozen_config.get("seed"),
    }


def _write_outputs(
    out_dir: Path,
    *,
    run_id: str,
    result: dict[str, Any],
    manifest_extra: Mapping[str, Any],
    command: list[str] | None,
    started_at: str,
) -> None:
    write_json(out_dir / "review_evaluation.json", result)
    manifest = {
        "run_id": run_id,
        "stage": "review_evaluation",
        "status": result["status"],
        "reason": result.get("reason"),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "command": command or [],
        "commands": [command] if command else [],
        "versions": collect_versions(),
        "git_head": git_head(ROOT),
        **manifest_extra,
        "paths": {
            "evaluation": _output_rel(out_dir, out_dir / "review_evaluation.json"),
            "manifest": _output_rel(out_dir, out_dir / "manifest.json"),
            **dict(manifest_extra.get("paths", {})),
        },
    }
    write_json(out_dir / "manifest.json", manifest)


def run_review_evaluation(
    *,
    frozen_run_dir: Path | str,
    review_dir: Path | str,
    out_dir: Path | str,
    labels_path: Path | str | None = None,
    run_id: str | None = None,
    command: list[str] | None = None,
    force: bool = False,
    preliminary: bool = False,
) -> dict[str, Any]:
    """Проверяет заморозку, строит предложения и оценивает проверенные метки."""
    frozen_run_dir = Path(frozen_run_dir)
    review_dir = Path(review_dir)
    out_dir = _prepare_out_dir(Path(out_dir), force=force)
    run_id = run_id or out_dir.name
    started_at = datetime.now(UTC).isoformat()
    validation = validate_frozen_run(frozen_run_dir)
    if not validation["ok"]:
        frozen_meta = {
            "run_dir": _input_rel(frozen_run_dir),
            "config": _input_rel(frozen_run_dir / "frozen_config.json"),
            "params": _input_rel(frozen_run_dir / "frozen_params.json"),
            "manifest": _input_rel(frozen_run_dir / "manifest.json"),
        }
        frozen_params_raw = validation.get("frozen_params")
        frozen_params_for_checks = (
            frozen_params_raw if isinstance(frozen_params_raw, Mapping) else None
        )
        input_checksums = _input_checksums(
            _frozen_input_paths(frozen_run_dir, frozen_params_for_checks)
        )
        result: dict[str, Any] = {
            "status": "оценка отключена",
            "labels_available": False,
            "reason": validation["reason"],
            "windows": 0,
            "windows_labeled": 0,
            "windows_total": 0,
            "missing_windows": [],
            "unfinished_windows": [],
            "disputed_windows": [],
            "methods": {},
            "frozen": frozen_meta,
            "params": None,
            "seed": None,
            "inputs": input_checksums,
            "commands": [command] if command else [],
            "versions": collect_versions(),
            "git_head": git_head(ROOT),
        }
        _write_outputs(
            out_dir,
            run_id=run_id,
            result=result,
            manifest_extra={
                "labels_available": False,
                "windows": 0,
                "windows_labeled": 0,
                "windows_total": 0,
                "missing_windows": [],
                "unfinished_windows": [],
                "disputed_windows": [],
                "seed": None,
                "params": None,
                "frozen": frozen_meta,
                "input_checksums": input_checksums,
                "paths": {},
            },
            command=command,
            started_at=started_at,
        )
        return result
    frozen_config = validation["frozen_config"]
    frozen_params = validation["frozen_params"]
    assert isinstance(frozen_config, dict)
    assert isinstance(frozen_params, dict)
    review_paths = _review_paths(review_dir)
    windows_path = review_paths["windows"]
    key_path = review_paths["key"]
    signals_path = review_paths["signals"]
    if not windows_path.exists():
        raise ValueError(f"нет файла {_input_rel(windows_path)}")
    if not signals_path.exists():
        raise ValueError(f"нет файла {_input_rel(signals_path)}")
    windows = load_windows(windows_path)
    signals = load_signals(signals_path)
    labels_file = (
        Path(labels_path)
        if labels_path is not None
        else _default_labels_path(review_dir, review_paths)
    )
    if labels_path is not None and not labels_file.exists():
        raise ValueError(f"нет файла меток {_input_rel(labels_file)}")
    labels = (
        load_labels(labels_file, windows, allow_empty=True)
        if labels_file.exists()
        else {}
    )
    frozen_meta = _frozen_meta(frozen_run_dir, frozen_config, frozen_params)
    params_meta = _params_meta(frozen_config)
    input_paths = {
        **_frozen_input_paths(frozen_run_dir, frozen_params),
        "windows": windows_path,
        "key": key_path,
        "signals": signals_path,
        "labels": labels_file,
    }
    input_checksums = _input_checksums(input_paths)
    resolved_path = review_paths["labels_resolved"]
    is_resolved_file = labels_file.resolve() == resolved_path.resolve()
    is_preliminary = False
    disputed_windows: list[str] = []
    if is_resolved_file:
        check = verify_resolution_set(
            resolved_path=resolved_path,
            discrepancies_path=review_paths["discrepancies"],
            status_path=review_dir / "resolution_status.json",
            history_path=review_dir / "resolution_history.jsonl",
            labels1_path=review_paths.get("labels1"),
            labels2_path=review_paths.get("labels2"),
        )
        disputed_windows = check["disputed_windows"]
    elif labels and not preliminary:
        raise ValueError(
            f"файл {_input_rel(labels_file)} не является согласованным "
            f"{_input_rel(resolved_path)}; для предварительной оценки "
            "укажите --preliminary"
        )
    elif labels:
        is_preliminary = True
    coverage = label_coverage(labels, windows, disputed_windows=disputed_windows)
    finished_labels = coverage["finished"]
    disputed_set = set(disputed_windows)
    missing_windows = [w for w in coverage["missing_windows"] if w not in disputed_set]
    unfinished_windows = coverage["unfinished_windows"]
    base_result: dict[str, Any] = {
        "labels": _input_rel(labels_file),
        "preliminary": is_preliminary,
        "windows": 0,
        "windows_labeled": len(finished_labels),
        "windows_total": len(windows),
        "missing_windows": missing_windows,
        "unfinished_windows": unfinished_windows,
        "disputed_windows": disputed_windows,
        "methods": {},
        "frozen": frozen_meta,
        "params": params_meta,
        "seed": frozen_config.get("seed"),
        "inputs": input_checksums,
        "commands": [command] if command else [],
        "versions": collect_versions(),
        "git_head": git_head(ROOT),
    }
    if is_resolved_file:
        if disputed_windows:
            status = "есть расхождения"
            reason = f"спорные окна: {len(disputed_windows)}"
        elif missing_windows or unfinished_windows:
            status = "разметка не завершена"
            reason = (
                f"недостающие окна: {len(missing_windows)}; "
                f"незавершённые окна: {len(unfinished_windows)}"
            )
        elif not labels:
            status = "ожидается разметка"
            reason = "проверенные метки отсутствуют"
        else:
            status = None
            reason = None
    else:
        if not labels:
            status = "ожидается разметка"
            reason = "проверенные метки отсутствуют"
        else:
            status = None
            reason = None
    if status is not None:
        result = {
            **base_result,
            "status": status,
            "labels_available": False,
            "reason": reason,
        }
        _write_outputs(
            out_dir,
            run_id=run_id,
            result=result,
            manifest_extra={
                "labels_available": False,
                "windows": 0,
                "windows_labeled": len(finished_labels),
                "windows_total": len(windows),
                "missing_windows": missing_windows,
                "unfinished_windows": unfinished_windows,
                "disputed_windows": disputed_windows,
                "preliminary": is_preliminary,
                "seed": frozen_config.get("seed"),
                "params": params_meta,
                "frozen": frozen_meta,
                "input_checksums": input_checksums,
                "paths": {"labels": _input_rel(labels_file)},
            },
            command=command,
            started_at=started_at,
        )
        return result
    proposals = build_frozen_proposals(frozen_config, windows, signals)
    method_name = str(frozen_config["primary_detector"])
    evaluation = evaluate_review(
        labels,
        windows,
        proposals=proposals,
        methods=[method_name],
        tolerance_ms=float(frozen_config["tolerance_ms"]),
        complete=True,
    )
    proposals_path = out_dir / "proposals.csv"
    write_proposals(proposals_path, proposals)
    result = {
        "status": (
            "ok" if not is_preliminary else "предварительная оценка (не согласовано)"
        ),
        "labels_available": True,
        "preliminary": is_preliminary,
        "labels": _input_rel(labels_file),
        "windows": evaluation["windows"],
        "windows_labeled": evaluation["windows_labeled"],
        "windows_total": evaluation["windows_total"],
        "missing_windows": evaluation["missing_windows"],
        "unfinished_windows": evaluation["unfinished_windows"],
        "disputed_windows": disputed_windows,
        "methods": evaluation["methods"],
        "evaluation": evaluation,
        "frozen": frozen_meta,
        "params": params_meta,
        "seed": frozen_config.get("seed"),
        "proposals": _output_rel(out_dir, proposals_path),
        "inputs": input_checksums,
        "commands": [command] if command else [],
        "versions": collect_versions(),
        "git_head": git_head(ROOT),
    }
    if is_preliminary:
        result["reason"] = (
            f"метки {_input_rel(labels_file)} не являются согласованным "
            f"{_input_rel(resolved_path)}; оценка предварительная, "
            "не согласованная"
        )
    _write_outputs(
        out_dir,
        run_id=run_id,
        result=result,
        manifest_extra={
            "labels_available": True,
            "windows": evaluation["windows"],
            "windows_labeled": evaluation["windows_labeled"],
            "windows_total": evaluation["windows_total"],
            "missing_windows": evaluation["missing_windows"],
            "unfinished_windows": evaluation["unfinished_windows"],
            "disputed_windows": disputed_windows,
            "preliminary": is_preliminary,
            "seed": frozen_config.get("seed"),
            "params": params_meta,
            "frozen": frozen_meta,
            "input_checksums": input_checksums,
            "paths": {
                "labels": _input_rel(labels_file),
                "proposals": _output_rel(out_dir, proposals_path),
            },
        },
        command=command,
        started_at=started_at,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-run-dir",
        type=Path,
        default=DEFAULT_FROZEN_RUN_DIR,
        help="каталог с frozen_config.json, frozen_params.json и manifest.json",
    )
    parser.add_argument(
        "--review-dir",
        type=Path,
        default=DEFAULT_REVIEW_DIR,
        help="каталог обезличенного набора окон и меток",
    )
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--preliminary",
        action="store_true",
        help=(
            "разрешить предварительную оценку по файлу, не являющемуся "
            "labels_resolved.csv (результат помечается preliminary)"
        ),
    )
    args = parser.parse_args(argv)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    command = _relative_command(
        [sys.executable, str(Path(__file__).resolve()), *raw_argv]
    )
    if args.run_id:
        run_id = args.run_id
    elif args.out_dir:
        run_id = Path(args.out_dir).name
    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-review"
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.results_root) / run_id
    try:
        result = run_review_evaluation(
            frozen_run_dir=args.frozen_run_dir,
            review_dir=args.review_dir,
            out_dir=out_dir,
            labels_path=args.labels,
            run_id=run_id,
            command=command,
            force=args.force,
            preliminary=args.preliminary,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    compact = {
        "status": result["status"],
        "labels_available": result["labels_available"],
        "preliminary": result.get("preliminary", False),
        "reason": result.get("reason"),
        "run_id": run_id,
        "out_dir": _input_rel(out_dir),
        "windows": result.get("windows", 0),
        "windows_labeled": result.get("windows_labeled", 0),
        "windows_total": result.get("windows_total", 0),
        "missing_windows": result.get("missing_windows", []),
        "unfinished_windows": result.get("unfinished_windows", []),
        "disputed_windows": result.get("disputed_windows", []),
        "methods": {
            method: {
                "has_decisions": data.get("has_decisions"),
                "status": data.get("status"),
                "counts": data.get("counts"),
                "metrics": data.get("metrics"),
                "detector": data.get("detector"),
                "filtered": data.get("filtered"),
            }
            for method, data in result.get("methods", {}).items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    if result["status"] in (
        "оценка отключена",
        "разметка не завершена",
        "есть расхождения",
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
