#!/usr/bin/env python3
"""Способ 2: согласие с машинной разметкой Apnea-ECG.

Прогоняются все 70 записей Apnea-ECG (RECORDS без *r). Ориентир — метки N
(qrs), которые являются машинными, а не экспертными. Для каждого детектора
(xqrs, neurokit) берутся сохранённые предложения пиков из
results/tables/batch/<name>.csv.gz; v2-решения вычисляются на тех же пиках и
той же ЭКГ блоками по 20 окон с контекстом context_s, как в потоковом batch,
поэтому совпадают с финальным candidate-прогоном. Legacy-решения берутся из
потока (decision == accept).

Отдельно публикуются:
- полные записи (все 70);
- выбранные окна (420 окон Apnea-ECG из старого batch_peaks/batch_rr);
- leave-one-out для связанных записей c05/c06.

Пример:
    PYTHONPATH=src python scripts/evaluate_apnea.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.data import header, qrs, read  # noqa: E402
from vkr.detection import intervals  # noqa: E402
from vkr.evaluation_v2 import (  # noqa: E402
    aggregate_counts,
    evaluate_rr,
    flatten_counts,
    flatten_metrics,
    metrics_from_counts,
)
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.rejection import assess_intervals_for_mode  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_DATA = ROOT.parent / "data/apnea-ecg"
DEFAULT_TABLES = ROOT / "results/tables"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/evaluation/apnea"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/evaluation/apnea"

PUBLISHED = {
    ("neurokit", "before"): (2307865, 2219759, 8900040, 9708),
    ("neurokit", "legacy"): (1749289, 1731648, 5992190, 1413),
    ("xqrs", "before"): (2434939, 2065480, 48403800, 489670),
    ("xqrs", "legacy"): (891293, 828498, 2451610, 635),
}


def _stage_meta(
    stage: str, config: dict[str, Any] | None, method: str
) -> dict[str, Any]:
    config = config or {}
    if stage == "before":
        return {
            "version": "no_rejection",
            "threshold": 0.0,
            "rejection_mode": "no_rejection",
            "ppg_mode": "off",
            "detector": method,
        }
    if stage == "legacy":
        return {
            "version": "legacy",
            "threshold": float(config["threshold"]),
            "rejection_mode": "legacy",
            "ppg_mode": "off",
            "detector": method,
        }
    return {
        "version": "v2",
        "threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "detector": method,
    }


def _read_stream(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def _parse_peaks(text: str | None) -> np.ndarray:
    if text is None:
        return np.array([], dtype=int)
    text = str(text).strip()
    if not text or text.lower() == "nan":
        return np.array([], dtype=int)
    return np.array([int(v) for v in text.split()], dtype=int)


def _evaluate_method(
    ref: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    proposed: np.ndarray,
    legacy_keep: np.ndarray,
    v2_labels: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    rr_all = 1000.0 * np.diff(peaks) / fs if len(peaks) >= 2 else np.array([])
    ix = np.flatnonzero(proposed)
    rr = rr_all[ix]
    v2_keep = proposed & (v2_labels == "accept")
    v2_review = proposed & (v2_labels == "review")
    v2_reject = proposed & (v2_labels == "reject")
    stages = {
        "before": {
            "keep": np.ones(len(ix), dtype=bool),
            "review": np.zeros(len(ix), dtype=bool),
            "reject": np.zeros(len(ix), dtype=bool),
        },
        "legacy": {
            "keep": legacy_keep[ix],
            "review": np.zeros(len(ix), dtype=bool),
            "reject": ~legacy_keep[ix],
        },
        "v2": {
            "keep": v2_keep[ix],
            "review": v2_review[ix],
            "reject": v2_reject[ix],
        },
    }
    breaks = max(0, len(peaks) - 1) - int(proposed.sum())
    return evaluate_rr(
        ref,
        peaks,
        fs,
        ix,
        rr,
        stages,
        complete=True,
        tolerance_ms=float(config["tolerance_ms"]),
        breaks=breaks,
    )


def process_record(job: tuple[str, dict[str, Any], str, str]) -> dict[str, Any]:
    name, config, data_dir, tables_dir = job
    t0 = time.perf_counter()
    p = Path(data_dir) / name
    fs, n, _ = header(p)
    stream = _read_stream(Path(tables_dir) / "batch" / f"{name}.csv.gz")
    by_method: dict[str, tuple[list[dict[str, str]], np.ndarray]] = {}
    for method in ("xqrs", "neurokit"):
        rows = [row for row in stream if row["method"] == method]
        peaks = np.array([int(row["sample"]) for row in rows], dtype=int)
        by_method[method] = (rows, peaks)
    ref = qrs(p)
    # v2-решения считаются блоками по 20 окон с контекстом context_s, как в
    # потоковом batch (src/vkr/experiment.py: blocks), чтобы совпадать с
    # финальным candidate-прогоном.
    w = fs * int(config["seconds"])
    context = int(config["context_s"]) * fs
    v2_by_method: dict[str, dict[int, str]] = {"xqrs": {}, "neurokit": {}}
    elapsed_by_method = {"xqrs": 0.0, "neurokit": 0.0}
    for start in range(0, n, 20 * w):
        stop = min(n, start + 20 * w)
        a = max(0, start - context)
        b = min(n, stop + context)
        x = read(p, a, b, ["ECG"])
        local: dict[str, np.ndarray] = {}
        joins: dict[str, int] = {}
        for method in ("xqrs", "neurokit"):
            peaks = by_method[method][1]
            in_chunk = peaks[(peaks >= start) & (peaks < stop)]
            before = peaks[peaks < start]
            join = 0
            if len(before) and int(before[-1]) >= a:
                in_chunk = np.r_[int(before[-1]), in_chunk]
                join = 1
            local[method] = in_chunk - a
            joins[method] = join
        for method in ("xqrs", "neurokit"):
            peaks_local = local[method]
            if len(peaks_local) < 2:
                continue
            other = local["neurokit" if method == "xqrs" else "xqrs"]
            t1 = time.perf_counter()
            results = assess_intervals_for_mode(
                x,
                peaks_local,
                fs,
                "v2_ecg",
                config,
                other_peaks=other,
                breaks=None,
                ppg_ok=False,
            )
            elapsed_by_method[method] += time.perf_counter() - t1
            by_end = {int(r.end): r.decision.label for r in results}
            ix, _ = intervals(peaks_local, x[:, 0], fs)
            durations = {int(i) + 1 for i in ix}
            for j in range(joins[method], len(peaks_local)):
                sample_abs = a + int(peaks_local[j])
                if start <= sample_abs < stop:
                    if j in durations:
                        v2_by_method[method][sample_abs] = by_end.get(
                            int(peaks_local[j]), "start_or_gap"
                        )
                    else:
                        v2_by_method[method][sample_abs] = "start_or_gap"
    out: dict[str, Any] = {"record": name, "methods": {}}
    for method in ("xqrs", "neurokit"):
        rows, peaks = by_method[method]
        n_int = max(0, len(peaks) - 1)
        proposed = np.zeros(n_int, dtype=bool)
        legacy_keep = np.zeros(n_int, dtype=bool)
        v2_labels = np.full(n_int, "start_or_gap", dtype=object)
        for j in range(1, len(rows)):
            row = rows[j]
            if row["rr_ms"] != "":
                proposed[j - 1] = True
                legacy_keep[j - 1] = row["decision"] == "accept"
            end = int(row["sample"])
            if end in v2_by_method[method]:
                v2_labels[j - 1] = v2_by_method[method][end]
        result = _evaluate_method(
            ref, peaks, fs, proposed, legacy_keep, v2_labels, config
        )
        n_results = sum(
            1 for value in v2_by_method[method].values() if value != "start_or_gap"
        )
        out["methods"][method] = {
            "result": result,
            "elapsed_s": elapsed_by_method[method],
            "n_peaks": int(len(peaks)),
            "n_results": int(n_results),
        }
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def process_window(job: tuple[dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    meta, config, data_dir = job
    record = meta["record"]
    sample = int(meta["sample"])
    fs = int(meta["fs"])
    w = int(round(float(config["seconds"]) * fs))
    p = Path(data_dir) / record
    x = read(p, sample, sample + w, ["ECG"])
    ref = meta["qrs"]
    out: dict[str, Any] = {
        "patient": meta["patient"],
        "record": record,
        "id": meta["id"],
        "sample": sample,
        "fs": fs,
        "source": meta["source"],
        "methods": {},
    }
    for method in ("xqrs", "neurokit"):
        peaks = meta["peaks"][method]
        other = meta["peaks"]["neurokit" if method == "xqrs" else "xqrs"]
        results = assess_intervals_for_mode(
            x,
            peaks,
            fs,
            "v2_ecg",
            config,
            other_peaks=other,
            breaks=np.isnan(x[:, 0]),
            ppg_ok=False,
        )
        by_end = {int(r.end): r.decision.label for r in results}
        n_int = max(0, len(peaks) - 1)
        proposed = np.zeros(n_int, dtype=bool)
        legacy_keep = np.zeros(n_int, dtype=bool)
        v2_labels = np.full(n_int, "start_or_gap", dtype=object)
        legacy = meta["legacy"][method]
        for j in range(1, len(peaks)):
            end_rel = int(peaks[j])
            if end_rel in legacy:
                proposed[j - 1] = True
                legacy_keep[j - 1] = legacy[end_rel] == "accept"
            if end_rel in by_end:
                v2_labels[j - 1] = by_end[end_rel]
        result = _evaluate_method(
            ref, peaks, fs, proposed, legacy_keep, v2_labels, config
        )
        out["methods"][method] = result
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary_rows(
    per_item: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    complete: bool = True,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Суммы по записям/окнам и метрики из сумм."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in per_item:
        key = tuple(item[k] for k in key_fields)
        groups.setdefault(key, []).append(item)
    rows: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda v: tuple(str(x) for x in v)):
        items = groups[key]
        base = dict(zip(key_fields, key))
        for method in ("xqrs", "neurokit"):
            method_items = [it for it in items if it["method"] == method]
            if not method_items:
                continue
            for stage in ("before", "legacy", "v2"):
                counts = aggregate_counts(
                    [it["stages"][stage]["counts"] for it in method_items],
                    complete=complete,
                )
                metrics = metrics_from_counts(counts)
                rows.append(
                    {
                        **base,
                        "method": method,
                        "stage": stage,
                        **_stage_meta(stage, config, method),
                        "n_items": len(method_items),
                        **flatten_counts(counts),
                        **flatten_metrics(metrics),
                    }
                )
    return rows


def _aggregate_methods(
    per_item: list[dict[str, Any]],
    *,
    complete: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in ("xqrs", "neurokit"):
        items = [it for it in per_item if it["method"] == method]
        if not items:
            continue
        out[method] = {}
        for stage in ("before", "legacy", "v2"):
            counts = aggregate_counts(
                [it["stages"][stage]["counts"] for it in items], complete=complete
            )
            out[method][stage] = {
                "counts": counts,
                "metrics": metrics_from_counts(counts),
            }
    return out


def _flatten_record_results(
    record_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in record_results:
        for method, data in rec["methods"].items():
            result = data["result"]
            for stage, stage_data in result["stages"].items():
                rows.append(
                    {
                        "record": rec["record"],
                        "method": method,
                        "stage": stage,
                        "elapsed_s": data["elapsed_s"],
                        "n_peaks": data["n_peaks"],
                        "n_results": data["n_results"],
                        "peaks": result["peaks"],
                        "stages": {stage: stage_data},
                    }
                )
    return rows


def _load_windows(
    tables_dir: Path,
) -> list[dict[str, Any]]:
    peaks_path = tables_dir / "batch_peaks.csv"
    rr_path = tables_dir / "batch_rr.csv"
    windows: dict[str, dict[str, Any]] = {}
    with peaks_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            patient = row["patient"]
            if patient.startswith("p") or patient == "model":
                continue
            if row["kind"] != "control":
                continue
            wid = row["id"]
            meta = windows.setdefault(
                wid,
                {
                    "patient": patient,
                    "record": row["record"],
                    "id": wid,
                    "sample": int(row["sample"]),
                    "fs": int(row["fs"]),
                    "source": row["source"],
                    "peaks": {},
                    "legacy": {},
                },
            )
            meta["peaks"][row["method"]] = _parse_peaks(row["relative_samples"])
    with rr_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            patient = row["patient"]
            if patient.startswith("p") or patient == "model":
                continue
            if row["kind"] != "control":
                continue
            wid = row["id"]
            if wid not in windows:
                continue
            meta = windows[wid]
            method = row["method"]
            if row["rr_ms"] == "":
                continue
            end_rel = int(row["end"]) - int(meta["sample"])
            meta["legacy"].setdefault(method, {})[end_rel] = row["decision"]
    out: list[dict[str, Any]] = []
    for wid in sorted(windows):
        meta = windows[wid]
        meta["qrs"] = meta["peaks"].get("qrs", np.array([], dtype=int))
        for method in ("xqrs", "neurokit"):
            meta["peaks"].setdefault(method, np.array([], dtype=int))
            meta["legacy"].setdefault(method, {})
        out.append(meta)
    return out


def _leave_one_out(
    record_results: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    per_item: list[dict[str, Any]] = []
    for rec in record_results:
        for method, data in rec["methods"].items():
            per_item.append(
                {
                    "record": rec["record"],
                    "method": method,
                    "stages": data["result"]["stages"],
                }
            )
    full = _aggregate_methods(per_item, complete=True)
    scopes = {
        "full": set(),
        "exclude_c05": {"c05"},
        "exclude_c06": {"c06"},
        "exclude_c05_c06": {"c05", "c06"},
    }
    rows: list[dict[str, Any]] = []
    for scope, excluded in scopes.items():
        subset = [it for it in per_item if it["record"] not in excluded]
        agg = _aggregate_methods(subset, complete=True)
        for method in ("xqrs", "neurokit"):
            for stage in ("before", "legacy", "v2"):
                counts = agg[method][stage]["counts"]
                metrics = agg[method][stage]["metrics"]
                base_counts = full[method][stage]["counts"]
                base_metrics = full[method][stage]["metrics"]
                row = {
                    "scope": scope,
                    "excluded": "|".join(sorted(excluded)),
                    "method": method,
                    "stage": stage,
                    **_stage_meta(stage, config, method),
                    "n_records": len({it["record"] for it in subset}),
                    **flatten_counts(counts),
                    **flatten_metrics(metrics),
                }
                for name in (
                    "coverage",
                    "mae",
                    "over50",
                    "wrong",
                    "issued_share",
                    "review_share",
                ):
                    cur = metrics[name]["value"]
                    base = base_metrics[name]["value"]
                    row[f"delta_{name}"] = (
                        None if cur is None or base is None else cur - base
                    )
                for name in (
                    "issued",
                    "matched",
                    "bad",
                    "unmatched_accepted",
                    "review",
                ):
                    row[f"delta_count_{name}"] = counts[name] - base_counts[name]
                rows.append(row)
    return rows


def run(
    config_path: Path,
    data_dir: Path,
    tables_dir: Path,
    out_dir: Path,
    docs_dir: Path,
    workers: int,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    names = [
        line.strip()
        for line in (data_dir / "RECORDS").read_text().splitlines()
        if line.strip() and not line.strip().endswith("r")
    ]
    if len(names) != 70:
        raise ValueError(f"ожидалось 70 записей Apnea-ECG, получено {len(names)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(name, config, str(data_dir), str(tables_dir)) for name in names]
    record_results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(process_record, jobs, chunksize=1):
                record_results.append(result)
    else:
        for job in jobs:
            record_results.append(process_record(job))
    full_elapsed = time.perf_counter() - t0
    record_results.sort(key=lambda r: r["record"])
    # Полные записи: строки по записям и сводка.
    full_rows: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    for rec in record_results:
        for method, data in rec["methods"].items():
            result = data["result"]
            for stage, stage_data in result["stages"].items():
                full_rows.append(
                    {
                        "record": rec["record"],
                        "method": method,
                        "stage": stage,
                        "elapsed_s": data["elapsed_s"],
                        "n_peaks": data["n_peaks"],
                        "n_results": data["n_results"],
                        **flatten_counts(stage_data["counts"]),
                        **flatten_metrics(stage_data["metrics"]),
                    }
                )
            per_item.append(
                {
                    "record": rec["record"],
                    "method": method,
                    "stages": result["stages"],
                }
            )
    full_summary = _summary_rows(
        [
            {
                "record": it["record"],
                "method": it["method"],
                "stages": it["stages"],
            }
            for it in per_item
        ],
        key_fields=(),
        complete=True,
        config=config,
    )
    _write_csv(out_dir / "full_records.csv", full_rows)
    _write_csv(out_dir / "full_summary.csv", full_summary)
    # Окна Apnea-ECG.
    windows = _load_windows(tables_dir)
    t1 = time.perf_counter()
    window_jobs = [(meta, config, str(data_dir)) for meta in windows]
    window_results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(process_window, window_jobs, chunksize=4):
                window_results.append(result)
    else:
        for job in window_jobs:
            window_results.append(process_window(job))
    windows_elapsed = time.perf_counter() - t1
    window_rows: list[dict[str, Any]] = []
    window_items: list[dict[str, Any]] = []
    for win in window_results:
        for method, result in win["methods"].items():
            for stage, stage_data in result["stages"].items():
                window_rows.append(
                    {
                        "patient": win["patient"],
                        "record": win["record"],
                        "id": win["id"],
                        "sample": win["sample"],
                        "fs": win["fs"],
                        "source": win["source"],
                        "method": method,
                        "stage": stage,
                        **flatten_counts(stage_data["counts"]),
                        **flatten_metrics(stage_data["metrics"]),
                    }
                )
            window_items.append(
                {
                    "patient": win["patient"],
                    "record": win["record"],
                    "id": win["id"],
                    "source": win["source"],
                    "method": method,
                    "stages": result["stages"],
                }
            )
    window_summary = _summary_rows(
        window_items,
        key_fields=("source",),
        complete=True,
        config=config,
    )
    window_summary_all = _summary_rows(
        window_items,
        key_fields=(),
        complete=True,
        config=config,
    )
    _write_csv(out_dir / "windows.csv", window_rows)
    _write_csv(out_dir / "windows_summary.csv", window_summary + window_summary_all)
    # Leave-one-out c05/c06.
    loo_rows = _leave_one_out(record_results, config)
    _write_csv(out_dir / "leave_one_out.csv", loo_rows)
    # Проверка совпадения legacy с опубликованными числами.
    baseline_check: dict[str, Any] = {}
    for (method, stage), expected in PUBLISHED.items():
        row = next(
            r for r in full_summary if r["method"] == method and r["stage"] == stage
        )
        actual = (
            int(row["count_issued"]),
            int(row["count_matched"]),
            int(round(float(row["count_absolute_ms"]))),
            int(row["count_bad"]),
        )
        baseline_check[f"{method}/{stage}"] = {
            "expected": list(expected),
            "actual": list(actual),
            "match": actual == expected,
        }
    summary = {
        "config": str(config_path),
        "records": len(names),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "detectors": ["xqrs", "neurokit"],
        "reference": "qrs_machine",
        "reference_note": (
            "Метки N (qrs) в Apnea-ECG машинные, не экспертные; "
            "wrong среди всех выданных считается относительно них."
        ),
        "groups_note": (
            "c05 и c06 относятся к одной группе (group=c06); "
            "leave-one-out исключает по одной записи."
        ),
        "full_elapsed_s": full_elapsed,
        "windows_elapsed_s": windows_elapsed,
        "workers": workers,
        "full": _aggregate_methods(per_item, complete=True),
        "windows": _aggregate_methods(window_items, complete=True),
        "windows_by_source": {
            source: _aggregate_methods(
                [it for it in window_items if it["source"] == source],
                complete=True,
            )
            for source in sorted({it["source"] for it in window_items})
        },
        "leave_one_out": loo_rows,
        "baseline_check": baseline_check,
        "timing": {
            "full_elapsed_s": full_elapsed,
            "windows_elapsed_s": windows_elapsed,
            "total_elapsed_s": time.perf_counter() - t0,
            "per_record_elapsed_s": {
                rec["record"]: rec["elapsed_s"] for rec in record_results
            },
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    # Компактная сводка для docs.
    compact = {
        "config": str(config_path),
        "records": len(names),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "detectors": ["xqrs", "neurokit"],
        "reference": "qrs_machine",
        "reference_note": summary["reference_note"],
        "groups_note": summary["groups_note"],
        "full_elapsed_s": full_elapsed,
        "windows_elapsed_s": windows_elapsed,
        "workers": workers,
        "full": summary["full"],
        "windows": summary["windows"],
        "windows_by_source": summary["windows_by_source"],
        "leave_one_out": loo_rows,
        "baseline_check": baseline_check,
    }
    (docs_dir / "summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2)
    )
    lines = [
        "# Apnea-ECG: согласие с машинной разметкой",
        "",
        "Ориентир — метки N (qrs), машинные, не экспертные. "
        "Полные записи: 70; окна: 420 (выбранные из старого batch). "
        "c05 и c06 относятся к одной группе (group=c06); "
        "leave-one-out исключает по одной записи.",
        "",
        "## Полные записи (все 70)",
        "",
        "| Метод | Этап | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | wrong | review_share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("neurokit", "xqrs"):
        for stage in ("before", "legacy", "v2"):
            data = summary["full"][method][stage]
            c = data["counts"]
            m = data["metrics"]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    method,
                    stage,
                    c["issued"],
                    c["matched"],
                    _fmt(m["coverage"]),
                    _fmt(m["mae"]),
                    _fmt(m["over50"]),
                    c["unmatched_accepted"],
                    _fmt(m["wrong"]),
                    _fmt(m["review_share"]),
                )
            )
    lines += [
        "",
        "## Выбранные окна (420)",
        "",
        "| Метод | Этап | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | wrong | review_share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("neurokit", "xqrs"):
        for stage in ("before", "legacy", "v2"):
            data = summary["windows"][method][stage]
            c = data["counts"]
            m = data["metrics"]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    method,
                    stage,
                    c["issued"],
                    c["matched"],
                    _fmt(m["coverage"]),
                    _fmt(m["mae"]),
                    _fmt(m["over50"]),
                    c["unmatched_accepted"],
                    _fmt(m["wrong"]),
                    _fmt(m["review_share"]),
                )
            )
    lines += [
        "",
        "## Leave-one-out c05/c06",
        "",
        "| Исключено | Метод | Этап | Выдано | Сопоставлено | Покрытие | Δ покрытия | wrong | Δ wrong |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in loo_rows:
        if row["scope"] == "full":
            continue
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["excluded"],
                row["method"],
                row["stage"],
                row["count_issued"],
                row["count_matched"],
                row["coverage"],
                _fmt_delta(row["delta_coverage"]),
                row["wrong"],
                _fmt_delta(row["delta_wrong"]),
            )
        )
    lines += [
        "",
        "## Сверка legacy с опубликованными числами",
        "",
        "| Метод/этап | Ожидалось (выдано, сопоставлено, сумма мс, >50) | Получено | Совпало |",
        "|---|---|---|---|",
    ]
    for key, check in baseline_check.items():
        lines.append(
            f"| {key} | {tuple(check['expected'])} | {tuple(check['actual'])} | {check['match']} |"
        )
    (docs_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def _fmt(item: dict[str, Any]) -> str:
    value = item.get("value")
    if value is None:
        return "нет оценки"
    return f"{value:.4f}"


def _fmt_delta(value: float | None) -> str:
    if value is None:
        return "нет оценки"
    return f"{value:+.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--tables", default=str(DEFAULT_TABLES))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    args = parser.parse_args()
    summary = run(
        Path(args.config),
        Path(args.data),
        Path(args.tables),
        Path(args.out),
        Path(args.docs),
        args.workers,
    )
    print(
        json.dumps(
            {
                "out": args.out,
                "docs": args.docs,
                "records": summary["records"],
                "full_elapsed_s": summary["full_elapsed_s"],
                "windows_elapsed_s": summary["windows_elapsed_s"],
                "baseline_check": summary["baseline_check"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
