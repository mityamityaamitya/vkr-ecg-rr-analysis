#!/usr/bin/env python3
"""Способ 3: устойчивость MIMIC (искажённая ЭКГ против своих исходных пиков).

Для каждого окна из results/v2/20261219-v2/noise/windows.csv и каждого
сценария noise.variants_v2 запускаются детекторы xqrs и neurokit на исходной
и искажённой ЭКГ. Сравнение идёт с собственными исходными пиками детектора
(own_clean): это измеряет изменения относительно себя, а не истинную точность.
PPG-only (target=ppg) не входит в общую оценку детектора ЭКГ; при одинаковой
ЭКГ проверяется идентичность предложений пиков.

Истинная точность не заявляется: обезличенный набор review_set (48 окон)
не имеет проверенной разметки (labels_available=false).

Пример:
    PYTHONPATH=src python scripts/evaluate_mimic.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.data import read  # noqa: E402
from vkr.detection import detect, intervals  # noqa: E402
from vkr.evaluation_v2 import (  # noqa: E402
    evaluate_rr,
    flatten_counts,
    flatten_metrics,
    metrics_from_counts,
)
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.noise import variants_v2  # noqa: E402
from vkr.quality import quality  # noqa: E402
from vkr.rejection import assess, assess_intervals_for_mode  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_WINDOWS = ROOT / "results/v2/20261219-v2/noise/windows.csv"
DEFAULT_SEGMENTS = ROOT / "results/tables/segments.csv"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/evaluation/mimic"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/evaluation/mimic"
DEFAULT_REVIEW = ROOT / "results/v2/20261219-v2/evaluation/review_set/summary.json"

METHODS = ("xqrs", "neurokit")
COUNT_KEYS = (
    "tp",
    "fp",
    "fn",
    "proposed",
    "issued",
    "matched",
    "reference",
    "absolute_ms",
    "bad",
    "unmatched_accepted",
    "review",
    "reject",
    "breaks",
)
METRIC_KEYS = (
    "se",
    "ppv",
    "f1",
    "issued_share",
    "retained",
    "coverage",
    "mae",
    "over50",
    "unmatched_accepted_share",
    "wrong",
    "review_share",
    "reject_share",
    "breaks_share",
)
FIELDS = [
    "window_id",
    "patient",
    "record",
    "split",
    "third",
    "category",
    "segment",
    "start",
    "fs",
    "kind",
    "variant",
    "target",
    "level",
    "method",
    "stage",
    "version",
    "threshold",
    "rejection_mode",
    "ppg_mode",
    "detector",
    "in_overall_ecg",
    "ppg_ok",
    "n_peaks",
    "n_results",
    "n_results_ecg",
    "n_intervals",
    *[f"count_{key}" for key in COUNT_KEYS],
]
for _metric in METRIC_KEYS:
    FIELDS.extend(
        [
            f"{_metric}_num",
            f"{_metric}_den",
            _metric,
            f"{_metric}_status",
        ]
    )


def _window_id(row: dict[str, str]) -> str:
    return f"{row['record']}_{row['segment']}_{row['start']}"


def _stage_meta(stage: str, config: dict[str, Any], method: str) -> dict[str, Any]:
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
    if stage == "v2_ecg":
        return {
            "version": "v2",
            "threshold": float(rejection_params(config)["accept_threshold"]),
            "rejection_mode": "v2_ecg",
            "ppg_mode": "off",
            "detector": method,
        }
    return {
        "version": "v2",
        "threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_auto",
        "ppg_mode": "auto",
        "detector": method,
    }


def process_window(
    job: tuple[dict[str, Any], dict[str, Any], str, str],
) -> dict[str, Any]:
    meta, config, parts_dir, segments_path = job
    t0 = time.perf_counter()
    segments: dict[str, dict[str, str]] = {}
    with Path(segments_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            segments[row["segment"]] = row
    seg = segments[meta["segment"]]
    local_start = int(meta["start"]) - int(meta["segment_offset"])
    local_stop = int(meta["stop"]) - int(meta["segment_offset"])
    fs = int(meta["fs"])
    x = read(Path(seg["path"]), local_start, local_stop, ["II", "PLETH"])
    key = f"{meta['segment']}_{meta['start']}"
    items = list(variants_v2(x, fs, key, config))
    threshold = float(config["threshold"])
    tolerance_ms = float(config["tolerance_ms"])
    clean_peaks: dict[str, np.ndarray] = {}
    ecg_cache: dict[
        tuple[str, float, str], tuple[np.ndarray, dict[str, np.ndarray]]
    ] = {}
    identity_rows: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    wid = _window_id(meta)
    part_path = Path(parts_dir) / f"{wid}.csv.gz"
    with gzip.open(part_path, "wt", newline="", compresslevel=2) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for y, tag, details in items:
            kind = str(tag["kind"])
            variant = str(tag["variant"])
            target = str(tag["target"])
            level = float(tag["level"])
            in_overall = target != "ppg"
            ppg_ok = bool(
                y.shape[1] > 1
                and quality(y[:, 1], fs, 1, config)["category"] == "clean"
            )
            peaks = {method: detect(y[:, 0], fs, method) for method in METHODS}
            if kind == "control":
                clean_peaks = {method: peaks[method].copy() for method in METHODS}
            # Проверка идентичности ЭКГ и предложений пиков.
            if target == "ppg":
                ecg_equal = bool(np.array_equal(y[:, 0], x[:, 0], equal_nan=True))
                peaks_equal = all(
                    np.array_equal(peaks[method], clean_peaks[method])
                    for method in METHODS
                )
                identity_rows.append(
                    {
                        "window_id": wid,
                        "category": "ppg_vs_clean",
                        "kind": kind,
                        "variant": variant,
                        "level": level,
                        "ecg_equal": ecg_equal,
                        "peaks_equal": peaks_equal,
                    }
                )
            elif target in ("ecg", "both"):
                cache_key = (kind, level, variant)
                if target == "ecg":
                    ecg_cache[cache_key] = (
                        y[:, 0].copy(),
                        {method: peaks[method].copy() for method in METHODS},
                    )
                elif cache_key in ecg_cache:
                    ref_ecg, ref_peaks = ecg_cache[cache_key]
                    ecg_equal = bool(np.array_equal(y[:, 0], ref_ecg, equal_nan=True))
                    peaks_equal = all(
                        np.array_equal(peaks[method], ref_peaks[method])
                        for method in METHODS
                    )
                    identity_rows.append(
                        {
                            "window_id": wid,
                            "category": "both_vs_ecg",
                            "kind": kind,
                            "variant": variant,
                            "level": level,
                            "ecg_equal": ecg_equal,
                            "peaks_equal": peaks_equal,
                        }
                    )
            for method in METHODS:
                pred = peaks[method]
                other = peaks["neurokit" if method == "xqrs" else "xqrs"]
                ix, rr = intervals(pred, y[:, 0], fs)
                sc, _ = assess(y, pred, fs, ppg_ok)
                legacy_score = (
                    np.minimum(sc[ix], sc[ix + 1]) if len(ix) else np.array([])
                )
                legacy_keep = legacy_score >= threshold
                results = assess_intervals_for_mode(
                    y,
                    pred,
                    fs,
                    "v2_auto",
                    config,
                    other_peaks=other,
                    breaks=None,
                    ppg_ok=ppg_ok,
                )
                by_end = {int(r.end): r.decision.label for r in results}
                v2_labels = np.array(
                    [by_end.get(int(pred[i + 1]), "start_or_gap") for i in ix],
                    dtype=object,
                )
                v2_keep = v2_labels == "accept"
                v2_review = v2_labels == "review"
                v2_reject = v2_labels == "reject"
                if ppg_ok:
                    results_ecg = assess_intervals_for_mode(
                        y,
                        pred,
                        fs,
                        "v2_ecg",
                        config,
                        other_peaks=other,
                        breaks=None,
                        ppg_ok=False,
                    )
                    by_end_ecg = {int(r.end): r.decision.label for r in results_ecg}
                    v2_ecg_labels = np.array(
                        [by_end_ecg.get(int(pred[i + 1]), "start_or_gap") for i in ix],
                        dtype=object,
                    )
                else:
                    results_ecg = results
                    v2_ecg_labels = v2_labels
                v2_ecg_keep = v2_ecg_labels == "accept"
                v2_ecg_review = v2_ecg_labels == "review"
                v2_ecg_reject = v2_ecg_labels == "reject"
                breaks = max(0, len(pred) - 1) - len(ix)
                stages = {
                    "before": {
                        "keep": np.ones(len(ix), dtype=bool),
                        "review": np.zeros(len(ix), dtype=bool),
                        "reject": np.zeros(len(ix), dtype=bool),
                    },
                    "legacy": {
                        "keep": legacy_keep,
                        "review": np.zeros(len(ix), dtype=bool),
                        "reject": ~legacy_keep,
                    },
                    "v2": {
                        "keep": v2_keep,
                        "review": v2_review,
                        "reject": v2_reject,
                    },
                    "v2_ecg": {
                        "keep": v2_ecg_keep,
                        "review": v2_ecg_review,
                        "reject": v2_ecg_reject,
                    },
                }
                result = evaluate_rr(
                    clean_peaks[method],
                    pred,
                    fs,
                    ix,
                    rr,
                    stages,
                    complete=False,
                    tolerance_ms=tolerance_ms,
                    breaks=breaks,
                )
                for stage, stage_data in result["stages"].items():
                    row: dict[str, Any] = {
                        "window_id": wid,
                        "patient": meta["patient"],
                        "record": meta["record"],
                        "split": meta["split"],
                        "third": meta["third"],
                        "category": meta["category"],
                        "segment": meta["segment"],
                        "start": meta["start"],
                        "fs": fs,
                        "kind": kind,
                        "variant": variant,
                        "target": target,
                        "level": level,
                        "method": method,
                        "stage": stage,
                        **_stage_meta(stage, config, method),
                        "in_overall_ecg": in_overall,
                        "ppg_ok": ppg_ok,
                        "n_peaks": int(len(pred)),
                        "n_results": int(len(results)),
                        "n_results_ecg": int(len(results_ecg)),
                        "n_intervals": int(len(ix)),
                        **flatten_counts(stage_data["counts"]),
                        **flatten_metrics(stage_data["metrics"]),
                    }
                    rows.append(row)
                    writer.writerow(row)
    return {
        "window_id": wid,
        "elapsed_s": time.perf_counter() - t0,
        "n_scenarios": len(items),
        "n_rows": len(rows),
        "identity": identity_rows,
    }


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


def _sums_table(
    df: pd.DataFrame,
    key_fields: list[str],
    *,
    complete: bool = False,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(key_fields, dropna=False, sort=True)
    rows: list[dict[str, Any]] = []
    for key, group in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(key_fields, key))
        counts: dict[str, Any] = {
            "complete": complete,
        }
        for name in COUNT_KEYS:
            counts[name] = float(group[f"count_{name}"].sum())
        counts["absolute_ms"] = float(counts["absolute_ms"])
        for name in (
            "tp",
            "fp",
            "fn",
            "proposed",
            "issued",
            "matched",
            "reference",
            "bad",
            "unmatched_accepted",
            "review",
            "reject",
            "breaks",
        ):
            counts[name] = int(round(counts[name]))
        metrics = metrics_from_counts(counts)
        row = {
            **base,
            "n_windows": int(group["window_id"].nunique()),
            "n_records": int(group["record"].nunique()),
            **flatten_counts(counts),
            **flatten_metrics(metrics),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _mean_table(
    df: pd.DataFrame,
    key_fields: list[str],
    *,
    value_fields: list[str],
    count_field: str = "window_id",
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(key_fields, dropna=False, sort=True)
    rows: list[dict[str, Any]] = []
    for key, group in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(key_fields, key))
        row: dict[str, Any] = {
            **base,
            "n": int(group[count_field].nunique()),
        }
        for name in value_fields:
            values = pd.to_numeric(group[name], errors="coerce")
            mean = values.mean(skipna=True)
            row[f"mean_{name}"] = None if pd.isna(mean) else float(mean)
            row[f"mean_{name}_text"] = (
                "нет оценки" if pd.isna(mean) else f"{float(mean):.4f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_all(
    df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    overall = df[df["in_overall_ecg"].astype(str).str.lower() == "true"].copy()
    ppg_only = df[df["in_overall_ecg"].astype(str).str.lower() != "true"].copy()
    tables: dict[str, Any] = {}
    specs = {
        "aggregate_by_split": ["split", "kind", "target", "level", "method", "stage"],
        "aggregate_by_patient": [
            "split",
            "patient",
            "kind",
            "target",
            "level",
            "method",
            "stage",
        ],
        "aggregate_by_variant": [
            "split",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "stage",
        ],
        "aggregate_overall": ["method", "stage"],
    }
    for name, keys in specs.items():
        table = _sums_table(overall, keys, complete=False)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = table
    # Среднее по окнам (каждое окно равновесное; варианты одного окна зависимы).
    mean_window = _mean_table(
        overall,
        ["split", "kind", "variant", "target", "level", "method", "stage"],
        value_fields=list(METRIC_KEYS),
    )
    mean_window.to_csv(out_dir / "by_window_mean.csv", index=False)
    tables["by_window_mean"] = mean_window
    # По записям: суммы по интервалам и среднее по записям.
    record_keys = [
        "split",
        "patient",
        "record",
        "kind",
        "variant",
        "target",
        "level",
        "method",
        "stage",
    ]
    by_record = _sums_table(overall, record_keys, complete=False)
    by_record.to_csv(out_dir / "by_record.csv", index=False)
    tables["by_record"] = by_record
    if not by_record.empty:
        mean_record = _mean_table(
            by_record,
            ["split", "kind", "variant", "target", "level", "method", "stage"],
            value_fields=list(METRIC_KEYS),
            count_field="record",
        )
        mean_record.to_csv(out_dir / "by_record_mean.csv", index=False)
        tables["by_record_mean"] = mean_record
    # PPG-only отдельно.
    if not ppg_only.empty:
        ppg_table = _sums_table(
            ppg_only,
            ["split", "kind", "variant", "level", "method", "stage"],
            complete=False,
        )
        ppg_table.to_csv(out_dir / "ppg_only_summary.csv", index=False)
        tables["ppg_only_summary"] = ppg_table
    return tables


def run(
    config_path: Path,
    windows_path: Path,
    segments_path: Path,
    out_dir: Path,
    docs_dir: Path,
    workers: int,
    review_path: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "per_window_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    windows = list(csv.DictReader(windows_path.open(newline="")))
    jobs = [(row, config, str(parts_dir), str(segments_path)) for row in windows]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(process_window, jobs, chunksize=1):
                results.append(result)
    else:
        for job in jobs:
            results.append(process_window(job))
    elapsed = time.perf_counter() - t0
    # Объединяем пооконные части в один gzip CSV.
    combined = out_dir / "per_window.csv.gz"
    with gzip.open(combined, "wt", newline="", compresslevel=2) as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in windows:
            wid = _window_id(row)
            part = parts_dir / f"{wid}.csv.gz"
            if not part.exists():
                continue
            with gzip.open(part, "rt", newline="") as stream:
                reader = csv.DictReader(stream)
                for item in reader:
                    writer.writerow(item)
    shutil.rmtree(parts_dir)
    df = pd.read_csv(combined, compression="gzip")
    tables = _aggregate_all(df, out_dir)
    # Идентичность пиков при одинаковой ЭКГ.
    identity_rows: list[dict[str, Any]] = []
    for result in results:
        identity_rows.extend(result["identity"])
    _write_csv(out_dir / "identity_check.csv", identity_rows)
    identity_summary: dict[str, Any] = {}
    for category in ("ppg_vs_clean", "both_vs_ecg"):
        subset = [r for r in identity_rows if r["category"] == category]
        identity_summary[category] = {
            "checks": len(subset),
            "ecg_equal": sum(1 for r in subset if r["ecg_equal"]),
            "peaks_equal": sum(1 for r in subset if r["peaks_equal"]),
            "mismatches": sum(
                1 for r in subset if not (r["ecg_equal"] and r["peaks_equal"])
            ),
        }
    # Ссылка на обезличенный набор для ручной проверки.
    try:
        review_display = str(review_path.resolve().relative_to(ROOT))
    except ValueError:
        review_display = str(review_path)
    review_info: dict[str, Any] = {
        "path": review_display,
        "labels_available": False,
        "status": "нет проверенной разметки",
        "note": (
            "Обезличенный набор окон для ручной проверки не содержит "
            "проверенных меток; независимая оценка истинной точности не "
            "заявляется."
        ),
    }
    if review_path.exists():
        try:
            review_data = json.loads(review_path.read_text())
            review_info.update(
                {
                    "n_windows": review_data.get("n_windows"),
                    "labels_available": review_data.get("labels_available", False),
                    "status": review_data.get("status"),
                }
            )
        except OSError, json.JSONDecodeError:
            pass
    # Ключевые числа для сводки.
    overall = tables["aggregate_overall"]
    key_numbers: dict[str, Any] = {}
    if not overall.empty:
        for _, row in overall.iterrows():
            key_numbers[f"{row['method']}/{row['stage']}"] = {
                "issued": int(row["count_issued"]),
                "matched": int(row["count_matched"]),
                "reference": int(row["count_reference"]),
                "coverage": row["coverage"],
                "mae": row["mae"],
                "over50": row["over50"],
                "unmatched_accepted": int(row["count_unmatched_accepted"]),
                "review_share": row["review_share"],
            }
    summary = {
        "config": str(config_path),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_modes": ["v2_auto", "v2_ecg"],
        "ppg_modes": ["auto", "off"],
        "detectors": list(METHODS),
        "windows_csv": str(windows_path),
        "windows_total": len(windows),
        "windows_processed": len(results),
        "scenarios_per_window": 154,
        "rows": int(len(df)),
        "elapsed_s": elapsed,
        "workers": workers,
        "reference_type": "own_clean",
        "reference_note": (
            "Сравнение с собственными исходными пиками детектора (own_clean): "
            "измеряет изменения относительно себя, а не истинную точность."
        ),
        "ppg_only_excluded_from_overall": True,
        "dependence_note": (
            "Варианты одного окна зависимы; в таблицах есть n_windows и "
            "среднее по окнам/записям, а также суммы по интервалам."
        ),
        "identity": identity_summary,
        "review_set": review_info,
        "key_numbers": key_numbers,
        "timing": {
            "elapsed_s": elapsed,
            "per_window_elapsed_s": {r["window_id"]: r["elapsed_s"] for r in results},
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    compact = {
        "config": str(config_path),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_modes": ["v2_auto", "v2_ecg"],
        "ppg_modes": ["auto", "off"],
        "detectors": list(METHODS),
        "windows_total": len(windows),
        "windows_processed": len(results),
        "scenarios_per_window": 154,
        "elapsed_s": elapsed,
        "workers": workers,
        "reference_type": "own_clean",
        "reference_note": summary["reference_note"],
        "ppg_only_excluded_from_overall": True,
        "dependence_note": summary["dependence_note"],
        "identity": identity_summary,
        "review_set": review_info,
        "key_numbers": key_numbers,
    }
    (docs_dir / "summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2)
    )
    lines = [
        "# MIMIC: устойчивость к искажениям (own_clean)",
        "",
        "Сравнение с собственными исходными пиками детектора; это не истинная "
        "точность. PPG-only исключён из общей оценки детектора ЭКГ.",
        "",
        f"Окон обработано: {len(results)} из {len(windows)}; сценариев на окно: 154; "
        f"время: {elapsed:.1f} с, workers={workers}.",
        "",
        "## Идентичность пиков при одинаковой ЭКГ",
        "",
        "| Проверка | Проверок | ЭКГ совпала | Пики совпали | Расхождений |",
        "|---|---:|---:|---:|---:|",
    ]
    for category, data in identity_summary.items():
        lines.append(
            f"| {category} | {data['checks']} | {data['ecg_equal']} | "
            f"{data['peaks_equal']} | {data['mismatches']} |"
        )
    lines += [
        "",
        "## Общая оценка (control + ecg + both, без PPG-only)",
        "",
        "| Метод | Этап | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | review_share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("neurokit", "xqrs"):
        for stage in ("before", "legacy", "v2", "v2_ecg"):
            row = overall[(overall["method"] == method) & (overall["stage"] == stage)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    method,
                    stage,
                    int(r["count_issued"]),
                    int(r["count_matched"]),
                    r["coverage"],
                    r["mae"],
                    r["over50"],
                    int(r["count_unmatched_accepted"]),
                    r["review_share"],
                )
            )
    lines += [
        "",
        "## Разметка для истинной точности",
        "",
        f"Набор: `{review_info['path']}`; окон: {review_info.get('n_windows')}; "
        f"labels_available={review_info['labels_available']}; "
        f"статус: {review_info['status']}. {review_info['note']}",
    ]
    (docs_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--windows", default=str(DEFAULT_WINDOWS))
    parser.add_argument("--segments", default=str(DEFAULT_SEGMENTS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument("--review", default=str(DEFAULT_REVIEW))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    args = parser.parse_args()
    summary = run(
        Path(args.config),
        Path(args.windows),
        Path(args.segments),
        Path(args.out),
        Path(args.docs),
        args.workers,
        Path(args.review),
    )
    print(
        json.dumps(
            {
                "out": args.out,
                "docs": args.docs,
                "windows_processed": summary["windows_processed"],
                "elapsed_s": summary["elapsed_s"],
                "identity": summary["identity"],
                "review_set": summary["review_set"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
