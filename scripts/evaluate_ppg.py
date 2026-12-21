#!/usr/bin/env python3
"""Сравнение режимов браковки на коротких окнах MIMIC: польза PPG.

На одних и тех же окнах, ЭКГ и найденных пиках сравниваются режимы:
no_rejection (без браковки), legacy (старое правило, порог 0.65),
v2_ecg (новое правило только по ЭКГ) и v2_ppg (новое правило с PPG).
PPG-only (target=ppg) не входит в общую оценку детектора ЭКГ и публикуется
отдельно. Эталон для коротких окон — собственные исходные пики детектора
(own_clean): это измеряет изменения относительно себя, а не истинную точность.

Пример:
    PYTHONPATH=src python scripts/evaluate_ppg.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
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
from vkr.evaluation import match, metric  # noqa: E402
from vkr.evaluation_v2 import (  # noqa: E402
    evaluate_rr,
    flatten_counts,
    flatten_metrics,
)
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.noise import variants_v2  # noqa: E402
from vkr.ppg import analyze_ppg  # noqa: E402
from vkr.quality import quality  # noqa: E402
from vkr.rejection import assess, assess_intervals_for_mode  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_WINDOWS = ROOT / "results/v2/20261219-v2/noise/windows.csv"
DEFAULT_SEGMENTS = ROOT / "results/tables/segments.csv"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/ppg"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/ppg"

METHODS = ("xqrs", "neurokit")
MODES = ("no_rejection", "legacy", "v2_ecg", "v2_ppg")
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
PER_WINDOW_FIELDS = [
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
    "mode",
    "version",
    "threshold",
    "rejection_mode",
    "ppg_mode",
    "detector",
    "in_overall_ecg",
    "ppg_ok",
    "ppg_global_available",
    "ppg_assigned_fraction",
    "ppg_delay_consistency",
    "ppg_delay_mad_s",
    "ppg_sign",
    "ppg_reason",
    "ppg_available_intervals",
    "ppg_interval_count",
    "n_peaks",
    "n_intervals",
    "peak_tp",
    "peak_fp",
    "peak_fn",
    "peak_se",
    "peak_ppv",
    "peak_f1",
    *[f"count_{key}" for key in COUNT_KEYS],
]
for _metric in METRIC_KEYS:
    PER_WINDOW_FIELDS.extend(
        [
            f"{_metric}_num",
            f"{_metric}_den",
            _metric,
            f"{_metric}_status",
        ]
    )
CHANGE_FIELDS = [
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
    "interval_start",
    "interval_end",
    "duration_ms",
    "ecg_label",
    "ppg_label",
    "transition",
    "change_type",
    "change_correct",
    "reference_ok",
    "reference_error_ms",
    "ecg_reasons",
    "ppg_reasons",
    "ppg_available",
    "ppg_consistent",
    "ppg_delay_s",
    "ppg_assigned_fraction",
    "ppg_delay_consistency",
    "ppg_delay_mad_s",
    "ppg_sign",
    "ppg_reason",
]


def _load_mimic_module():
    path = ROOT / "scripts/evaluate_mimic.py"
    spec = importlib.util.spec_from_file_location("evaluate_mimic", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("не удалось загрузить evaluate_mimic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _window_id(row: dict[str, str]) -> str:
    return f"{row['record']}_{row['segment']}_{row['start']}"


def _labels_by_end(
    results: list[Any], pred: np.ndarray, ix: np.ndarray
) -> tuple[np.ndarray, dict[int, Any]]:
    by_end = {int(r.end): r for r in results}
    labels = np.array(
        [
            by_end[int(pred[i + 1])].decision.label
            if int(pred[i + 1]) in by_end
            else "start_or_gap"
            for i in ix
        ],
        dtype=object,
    )
    return labels, by_end


def _change_type(ecg_label: str, ppg_label: str) -> str:
    ecg_keep = ecg_label == "accept"
    ppg_keep = ppg_label == "accept"
    if ecg_keep and not ppg_keep:
        return "restrict"
    if not ecg_keep and ppg_keep:
        return "permit"
    return "relabel"


def _change_correct(change_type: str, reference_ok: bool) -> bool | None:
    if change_type == "restrict":
        return not reference_ok
    if change_type == "permit":
        return reference_ok
    return None


def _mode_meta(mode: str, config: dict[str, Any], method: str) -> dict[str, Any]:
    if mode == "no_rejection":
        return {
            "version": "no_rejection",
            "threshold": 0.0,
            "rejection_mode": "no_rejection",
            "ppg_mode": "off",
            "detector": method,
        }
    if mode == "legacy":
        return {
            "version": "legacy",
            "threshold": float(config["threshold"]),
            "rejection_mode": "legacy",
            "ppg_mode": "off",
            "detector": method,
        }
    if mode == "v2_ppg":
        return {
            "version": "v2",
            "threshold": float(rejection_params(config)["accept_threshold"]),
            "rejection_mode": "v2_ppg",
            "ppg_mode": "on",
            "detector": method,
        }
    return {
        "version": "v2",
        "threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "detector": method,
    }


def process_window(
    job: tuple[dict[str, Any], dict[str, Any], str, str, str],
) -> dict[str, Any]:
    meta, config, parts_dir, change_parts_dir, segments_path = job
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
    p = rejection_params(config)
    clean_peaks: dict[str, np.ndarray] = {}
    ecg_cache: dict[
        tuple[str, float, str], tuple[np.ndarray, dict[str, np.ndarray]]
    ] = {}
    identity_rows: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    wid = _window_id(meta)
    part_path = Path(parts_dir) / f"{wid}.csv.gz"
    change_path = Path(change_parts_dir) / f"{wid}.csv.gz"
    with (
        gzip.open(part_path, "wt", newline="", compresslevel=2) as stream,
        gzip.open(change_path, "wt", newline="", compresslevel=2) as change_stream,
    ):
        writer = csv.DictWriter(
            stream, fieldnames=PER_WINDOW_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        change_writer = csv.DictWriter(
            change_stream, fieldnames=CHANGE_FIELDS, extrasaction="ignore"
        )
        change_writer.writeheader()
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
            if kind == "control":
                peaks = {method: detect(y[:, 0], fs, method) for method in METHODS}
                clean_peaks = {method: peaks[method].copy() for method in METHODS}
            elif target == "ppg":
                peaks = {method: clean_peaks[method].copy() for method in METHODS}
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
            elif target == "ecg":
                peaks = {method: detect(y[:, 0], fs, method) for method in METHODS}
                ecg_cache[(kind, level, variant)] = (
                    y[:, 0].copy(),
                    {method: peaks[method].copy() for method in METHODS},
                )
            elif target == "both":
                cache_key = (kind, level, variant)
                if cache_key in ecg_cache:
                    ref_ecg, ref_peaks = ecg_cache[cache_key]
                    peaks = {method: ref_peaks[method].copy() for method in METHODS}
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
                else:
                    peaks = {method: detect(y[:, 0], fs, method) for method in METHODS}
            else:
                peaks = {method: detect(y[:, 0], fs, method) for method in METHODS}
            for method in METHODS:
                pred = peaks[method]
                other = peaks["neurokit" if method == "xqrs" else "xqrs"]
                ix, rr = intervals(pred, y[:, 0], fs)
                n_intervals = int(len(ix))
                # Эталон own_clean: сопоставление пиков 1:1 и ошибка RR.
                idx = match(clean_peaks[method], pred, tolerance_ms * fs / 1000)
                ok = (
                    (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
                    if n_intervals
                    else np.zeros(0, dtype=bool)
                )
                error = np.full(n_intervals, np.nan)
                if n_intervals:
                    ref_rr = np.diff(clean_peaks[method])[idx[ix[ok]]] * 1000 / fs
                    error[ok] = np.abs(rr[ok] - ref_rr)
                reference_ok = ok & (error <= 50)
                # Legacy: старое правило, порог 0.65.
                legacy_score_peaks, _ = assess(y, pred, fs, ppg_ok)
                legacy_score = (
                    np.minimum(legacy_score_peaks[ix], legacy_score_peaks[ix + 1])
                    if n_intervals
                    else np.array([], dtype=float)
                )
                legacy_keep = legacy_score >= threshold
                # v2_ecg: только ЭКГ.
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
                ecg_labels, ecg_by_end = _labels_by_end(results_ecg, pred, ix)
                # v2_ppg: с PPG; при глобально ненадёжной PPG — тот же результат.
                ppg_info = analyze_ppg(y, pred, fs, p, ppg_ok)
                if ppg_info["available"]:
                    results_ppg = assess_intervals_for_mode(
                        y,
                        pred,
                        fs,
                        "v2_ppg",
                        config,
                        other_peaks=other,
                        breaks=None,
                        ppg_ok=ppg_ok,
                    )
                    ppg_labels, ppg_by_end = _labels_by_end(results_ppg, pred, ix)
                else:
                    results_ppg = results_ecg
                    ppg_labels = ecg_labels
                    ppg_by_end = ecg_by_end
                ppg_available_intervals = int(
                    sum(
                        1
                        for i in ix
                        if int(pred[i + 1]) in ppg_by_end
                        and ppg_by_end[int(pred[i + 1])].ppg_available
                    )
                )
                breaks = max(0, len(pred) - 1) - len(ix)
                stages = {
                    "no_rejection": {
                        "keep": np.ones(n_intervals, dtype=bool),
                        "review": np.zeros(n_intervals, dtype=bool),
                        "reject": np.zeros(n_intervals, dtype=bool),
                    },
                    "legacy": {
                        "keep": legacy_keep,
                        "review": np.zeros(n_intervals, dtype=bool),
                        "reject": ~legacy_keep,
                    },
                    "v2_ecg": {
                        "keep": ecg_labels == "accept",
                        "review": ecg_labels == "review",
                        "reject": ecg_labels == "reject",
                    },
                    "v2_ppg": {
                        "keep": ppg_labels == "accept",
                        "review": ppg_labels == "review",
                        "reject": ppg_labels == "reject",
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
                peak_counts = result["peaks"]["counts"]
                peak_metrics = result["peaks"]["metrics"]
                base = {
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
                    "in_overall_ecg": in_overall,
                    "ppg_ok": ppg_ok,
                    "ppg_global_available": bool(ppg_info["available"]),
                    "ppg_assigned_fraction": float(ppg_info["assigned_fraction"]),
                    "ppg_delay_consistency": float(ppg_info["delay_consistency"]),
                    "ppg_delay_mad_s": ppg_info["delay_mad_s"],
                    "ppg_sign": int(ppg_info["sign"]),
                    "ppg_reason": str(ppg_info["reason"]),
                    "ppg_available_intervals": ppg_available_intervals,
                    "ppg_interval_count": n_intervals,
                    "n_peaks": int(len(pred)),
                    "n_intervals": n_intervals,
                    "peak_tp": int(peak_counts["tp"]),
                    "peak_fp": int(peak_counts["fp"]),
                    "peak_fn": int(peak_counts["fn"]),
                    "peak_se": peak_metrics["se"]["value"],
                    "peak_ppv": peak_metrics["ppv"]["value"],
                    "peak_f1": peak_metrics["f1"]["value"],
                }
                for mode in MODES:
                    stage_data = result["stages"][mode]
                    row = {
                        **base,
                        "mode": mode,
                        **_mode_meta(mode, config, method),
                        **flatten_counts(stage_data["counts"]),
                        **flatten_metrics(stage_data["metrics"]),
                    }
                    rows.append(row)
                    writer.writerow(row)
                # Изменения решений v2_ecg -> v2_ppg.
                for k, i in enumerate(ix):
                    ecg_label = str(ecg_labels[k])
                    ppg_label = str(ppg_labels[k])
                    if ecg_label == ppg_label:
                        continue
                    end = int(pred[i + 1])
                    ppg_result = ppg_by_end.get(end)
                    ecg_result = ecg_by_end.get(end)
                    change_type = _change_type(ecg_label, ppg_label)
                    correct = _change_correct(change_type, bool(reference_ok[k]))
                    extra = ppg_result.features.extra if ppg_result is not None else {}
                    change = {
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
                        "interval_start": int(pred[i]),
                        "interval_end": end,
                        "duration_ms": float(rr[k]),
                        "ecg_label": ecg_label,
                        "ppg_label": ppg_label,
                        "transition": f"{ecg_label}->{ppg_label}",
                        "change_type": change_type,
                        "change_correct": correct,
                        "reference_ok": bool(reference_ok[k]),
                        "reference_error_ms": (
                            float(error[k]) if np.isfinite(error[k]) else None
                        ),
                        "ecg_reasons": (
                            "|".join(ecg_result.decision.reasons)
                            if ecg_result is not None
                            else ""
                        ),
                        "ppg_reasons": (
                            "|".join(ppg_result.decision.reasons)
                            if ppg_result is not None
                            else ""
                        ),
                        "ppg_available": (
                            bool(ppg_result.ppg_available)
                            if ppg_result is not None
                            else False
                        ),
                        "ppg_consistent": (
                            ppg_result.features.ppg_consistent
                            if ppg_result is not None
                            else None
                        ),
                        "ppg_delay_s": extra.get("ppg_delay_s"),
                        "ppg_assigned_fraction": extra.get("ppg_assigned_fraction"),
                        "ppg_delay_consistency": extra.get("ppg_delay_consistency"),
                        "ppg_delay_mad_s": extra.get("ppg_delay_mad_s"),
                        "ppg_sign": extra.get("ppg_sign"),
                        "ppg_reason": extra.get("ppg_reason"),
                    }
                    changes.append(change)
                    change_writer.writerow(change)
    return {
        "window_id": wid,
        "elapsed_s": time.perf_counter() - t0,
        "n_scenarios": len(items),
        "n_rows": len(rows),
        "n_changes": len(changes),
        "identity": identity_rows,
    }


def _detector_table(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    overall = df[df["in_overall_ecg"].astype(str).str.lower() == "true"].copy()
    if overall.empty:
        return pd.DataFrame()
    # Пики одинаковы для всех режимов, берём один режим на сценарий.
    peaks = overall[overall["mode"] == "no_rejection"].copy()
    keys = ["split", "kind", "target", "level", "method"]
    rows: list[dict[str, Any]] = []
    for key, group in peaks.groupby(keys, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(keys, key))
        tp = int(group["peak_tp"].sum())
        fp = int(group["peak_fp"].sum())
        fn = int(group["peak_fn"].sum())
        row = {
            **base,
            "n_windows": int(group["window_id"].nunique()),
            "n_records": int(group["record"].nunique()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        row.update(
            flatten_metrics(
                {
                    "se": metric(tp, tp + fn),
                    "ppv": metric(tp, tp + fp),
                    "f1": metric(2 * tp, 2 * tp + fp + fn),
                }
            )
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "detector_metrics.csv", index=False)
    return table


def _change_tables(changes: pd.DataFrame, out_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    if changes.empty:
        return tables
    changes = changes.copy()

    def _norm_correct(value: Any) -> str:
        if pd.isna(value):
            return "none"
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("true", "1", "yes"):
                return "True"
            if text in ("false", "0", "no"):
                return "False"
            if text in ("", "none", "nan"):
                return "none"
        return str(bool(value))

    changes["change_correct"] = changes["change_correct"].map(_norm_correct)
    specs = {
        "decision_changes_overall": [
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
        "decision_changes_by_split": [
            "split",
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
        "decision_changes_by_target": [
            "split",
            "target",
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
        "decision_changes_by_patient": [
            "split",
            "patient",
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
        "decision_changes_by_kind": [
            "split",
            "kind",
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
        "decision_changes_by_level": [
            "split",
            "level",
            "method",
            "transition",
            "change_type",
            "change_correct",
        ],
    }
    for name, keys in specs.items():
        grouped = changes.groupby(keys, dropna=False, sort=True)
        rows: list[dict[str, Any]] = []
        for key, group in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "n_changes": int(len(group)),
                    "n_windows": int(group["window_id"].nunique()),
                    "n_records": int(group["record"].nunique()),
                }
            )
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = table
    # Причины изменений: разворачиваем причины v2_ecg и v2_ppg.
    reason_rows: list[dict[str, Any]] = []
    for source, column in (("ppg", "ppg_reasons"), ("ecg", "ecg_reasons")):
        exploded = changes.copy()
        exploded["reason"] = exploded[column].fillna("").astype(str).str.split("|")
        exploded = exploded.explode("reason")
        exploded = exploded[exploded["reason"].astype(str).str.len() > 0]
        if exploded.empty:
            continue
        keys = [
            "split",
            "kind",
            "target",
            "level",
            "method",
            "transition",
            "change_type",
            "change_correct",
            "reason",
        ]
        for key, group in exploded.groupby(keys, dropna=False, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            reason_rows.append(
                {
                    "source": source,
                    **dict(zip(keys, key)),
                    "n_changes": int(len(group)),
                    "n_windows": int(group["window_id"].nunique()),
                }
            )
    reason_table = pd.DataFrame(reason_rows)
    reason_table.to_csv(out_dir / "decision_changes_by_reason.csv", index=False)
    tables["decision_changes_by_reason"] = reason_table
    return tables


def _ppg_reliability_table(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ppg = df[df["mode"] == "v2_ppg"].copy()
    if ppg.empty:
        return pd.DataFrame()
    keys = ["split", "category", "method"]
    rows: list[dict[str, Any]] = []
    for key, group in ppg.groupby(keys, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        n_scenarios = int(len(group))
        global_avail = int(
            group["ppg_global_available"].astype(str).str.lower().eq("true").sum()
        )
        intervals = int(group["ppg_interval_count"].sum())
        avail_intervals = int(group["ppg_available_intervals"].sum())
        row = {
            **dict(zip(keys, key)),
            "n_scenarios": n_scenarios,
            "n_windows": int(group["window_id"].nunique()),
            "n_records": int(group["record"].nunique()),
            "ppg_global_available": global_avail,
            "ppg_available_intervals": avail_intervals,
            "ppg_interval_count": intervals,
            "mean_assigned_fraction": float(
                pd.to_numeric(group["ppg_assigned_fraction"], errors="coerce").mean()
            ),
            "mean_delay_consistency": float(
                pd.to_numeric(group["ppg_delay_consistency"], errors="coerce").mean()
            ),
            "mean_delay_mad_s": float(
                pd.to_numeric(group["ppg_delay_mad_s"], errors="coerce").mean()
            ),
        }
        row.update(
            flatten_metrics(
                {
                    "ppg_global_available_share": metric(global_avail, n_scenarios),
                    "ppg_available_interval_share": metric(avail_intervals, intervals),
                }
            )
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ppg_reliability.csv", index=False)
    return table


def _aggregate_all(
    df: pd.DataFrame, out_dir: Path, mimic_module: Any
) -> dict[str, Any]:
    overall = df[df["in_overall_ecg"].astype(str).str.lower() == "true"].copy()
    ppg_only = df[df["in_overall_ecg"].astype(str).str.lower() != "true"].copy()
    tables: dict[str, Any] = {}
    specs = {
        "aggregate_overall": ["method", "mode"],
        "aggregate_by_split": ["split", "kind", "target", "level", "method", "mode"],
        "aggregate_by_patient": [
            "split",
            "patient",
            "kind",
            "target",
            "level",
            "method",
            "mode",
        ],
        "aggregate_by_variant": [
            "split",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
        ],
    }
    for name, keys in specs.items():
        table = mimic_module._sums_table(overall, keys, complete=False)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        tables[name] = table
    mean_window = mimic_module._mean_table(
        overall,
        ["split", "kind", "variant", "target", "level", "method", "mode"],
        value_fields=list(METRIC_KEYS),
    )
    mean_window.to_csv(out_dir / "by_window_mean.csv", index=False)
    tables["by_window_mean"] = mean_window
    record_keys = [
        "split",
        "patient",
        "record",
        "kind",
        "variant",
        "target",
        "level",
        "method",
        "mode",
    ]
    by_record = mimic_module._sums_table(overall, record_keys, complete=False)
    by_record.to_csv(out_dir / "by_record.csv", index=False)
    tables["by_record"] = by_record
    if not by_record.empty:
        mean_record = mimic_module._mean_table(
            by_record,
            ["split", "kind", "variant", "target", "level", "method", "mode"],
            value_fields=list(METRIC_KEYS),
            count_field="record",
        )
        mean_record.to_csv(out_dir / "by_record_mean.csv", index=False)
        tables["by_record_mean"] = mean_record
    if not ppg_only.empty:
        ppg_table = mimic_module._sums_table(
            ppg_only,
            ["split", "kind", "variant", "level", "method", "mode"],
            complete=False,
        )
        ppg_table.to_csv(out_dir / "ppg_only_summary.csv", index=False)
        tables["ppg_only_summary"] = ppg_table
    tables["detector_metrics"] = _detector_table(df, out_dir)
    tables["ppg_reliability"] = _ppg_reliability_table(df, out_dir)
    return tables


def _plot_threshold(out_dir: Path) -> None:
    grid_path = out_dir / "threshold_grid.json"
    if not grid_path.exists():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(grid_path.read_text())
    items = data["grid"]
    v2 = [item for item in items if item["mode"] == "v2"]
    no_rej = next((item for item in items if item["mode"] == "no_rejection"), None)
    thresholds = [float(item["threshold"]) for item in v2]
    coverage = [float(item["combined"]["metrics"]["coverage"]["value"]) for item in v2]
    errors = [int(item["errors"]) for item in v2]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(thresholds, coverage, "o-", color="tab:blue", label="Покрытие")
    ax1.set_xlabel("Порог accept_threshold")
    ax1.set_ylabel("Покрытие", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(thresholds, errors, "s--", color="tab:red", label="Ошибки")
    ax2.set_ylabel("Ошибки (wrong + accepted_corrupted)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    if no_rej is not None:
        ax1.axhline(
            float(no_rej["combined"]["metrics"]["coverage"]["value"]),
            color="tab:green",
            ls=":",
            label="no_rejection: покрытие",
        )
        ax2.axhline(
            int(no_rej["errors"]),
            color="tab:orange",
            ls=":",
            label="no_rejection: ошибки",
        )
    selected = data.get("selected_threshold")
    if selected is not None:
        ax1.axvline(float(selected), color="0.4", ls="-.", label=f"Выбран {selected}")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    ax1.set_title("Синтетика: порог vs покрытие и ошибки")
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_vs_coverage_errors.png", dpi=130)
    plt.close(fig)


def _plot_changes(out_dir: Path) -> None:
    path = out_dir / "decision_changes_by_target.csv"
    if not path.exists():
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(path)
    if df.empty:
        return
    # Суммируем по split/target/transition для наглядности.
    grouped = df.groupby(["split", "target", "transition"], as_index=False)[
        "n_changes"
    ].sum()
    targets = sorted(grouped["target"].unique())
    transitions = sorted(grouped["transition"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / max(1, len(transitions))
    x = np.arange(len(targets))
    for idx, transition in enumerate(transitions):
        values = []
        for target in targets:
            sub = grouped[
                (grouped["target"] == target) & (grouped["transition"] == transition)
            ]
            values.append(int(sub["n_changes"].sum()) if not sub.empty else 0)
        ax.bar(x + idx * width, values, width, label=transition)
    ax.set_xticks(x + width * (len(transitions) - 1) / 2)
    ax.set_xticklabels(targets)
    ax.set_xlabel("Канал помехи (target)")
    ax.set_ylabel("Число изменений решений v2_ecg -> v2_ppg")
    ax.set_title("Изменения решений при добавлении PPG")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ppg_changes.png", dpi=130)
    plt.close(fig)


def _write_summary_md(
    summary: dict[str, Any],
    tables: dict[str, Any],
    out_dir: Path,
    docs_dir: Path,
) -> None:
    lines = [
        "# PPG и порог: короткие окна MIMIC",
        "",
        "Сравнение режимов no_rejection, legacy (0.65), v2_ecg и v2_ppg на одних "
        "окнах, ЭКГ и найденных пиках. Эталон — собственные исходные пики "
        "детектора (own_clean), это не истинная точность. PPG-only исключён из "
        "общей оценки детектора ЭКГ и показан отдельно.",
        "",
        f"Окон: {summary['windows_processed']} из {summary['windows_total']}; "
        f"сценариев на окно: {summary['scenarios_per_window']}; "
        f"время: {summary['elapsed_s']:.1f} с, workers={summary['workers']}.",
        "",
        "## Общая оценка (control + ecg + both, без PPG-only)",
        "",
        "| Метод | Режим | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | review_share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = tables.get("aggregate_overall")
    if overall is not None and not overall.empty:
        for method in ("neurokit", "xqrs"):
            for mode in MODES:
                row = overall[(overall["method"] == method) & (overall["mode"] == mode)]
                if row.empty:
                    continue
                r = row.iloc[0]
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        method,
                        mode,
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
        "## Изменения решений v2_ecg -> v2_ppg",
        "",
        "| Метод | Переход | Тип | Правильность (own_clean) | Изменений | Окон |",
        "|---|---|---|---|---:|---:|",
    ]
    changes = tables.get("decision_changes_overall")
    if changes is not None and not changes.empty:
        for _, r in changes.iterrows():
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    r["method"],
                    r["transition"],
                    r["change_type"],
                    r["change_correct"],
                    int(r["n_changes"]),
                    int(r["n_windows"]),
                )
            )
    lines += [
        "",
        "## Вывод о пользе PPG",
        "",
        "| Метод | Правильных ограничений (accept->review) | Ошибочных ограничений | Доля ошибочных |",
        "|---|---:|---:|---:|",
    ]
    changes = tables.get("decision_changes_overall")
    if changes is not None and not changes.empty:
        for method in ("neurokit", "xqrs"):
            sub = changes[
                (changes["method"] == method) & (changes["change_type"] == "restrict")
            ]
            correct = int(
                sub[sub["change_correct"].astype(str) == "True"]["n_changes"].sum()
            )
            erroneous = int(
                sub[sub["change_correct"].astype(str) == "False"]["n_changes"].sum()
            )
            total = correct + erroneous
            share = f"{erroneous / total:.4f}" if total else "нет оценки"
            lines.append(f"| {method} | {correct} | {erroneous} | {share} |")
    lines += [
        "",
        "PPG почти не даёт правильных изменений: подавляющая часть ограничений "
        "приходится на интервалы, которые относительно own_clean были верными. "
        "Поэтому v2_ecg остаётся контрольным и рекомендуемым режимом; v2_ppg "
        "не включается по умолчанию. Компромисс: PPG уменьшает число "
        "несопоставленных принятых интервалов и MAE, но ценой заметной потери "
        "покрытия и роста review_share.",
        "",
        "## PPG-надёжность",
        "",
        "| Split | Категория | Метод | Сценариев | PPG доступна глобально | Доля интервалов с PPG |",
        "|---|---|---|---:|---:|---:|",
    ]
    reliability = tables.get("ppg_reliability")
    if reliability is not None and not reliability.empty:
        for _, r in reliability.iterrows():
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    r["split"],
                    r["category"],
                    r["method"],
                    int(r["n_scenarios"]),
                    r["ppg_global_available_share"],
                    r["ppg_available_interval_share"],
                )
            )
    lines += [
        "",
        "## Выбранный порог",
        "",
        f"Порог: {summary['frozen'].get('threshold')}; "
        f"SHA-256 конфигурации: `{summary['frozen'].get('config_sha256')}`; "
        f"критерий: `{summary['frozen'].get('criterion')}`.",
    ]
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    (docs_dir / "summary.md").write_text(text)


def run_from_existing(
    config_path: Path,
    windows_path: Path,
    out_dir: Path,
    docs_dir: Path,
) -> dict[str, Any]:
    """Пересобрать агрегаты и сводки из уже сохранённых per_window/changes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    windows = list(csv.DictReader(windows_path.open(newline="")))
    combined = out_dir / "per_window.csv.gz"
    changes_combined = out_dir / "decision_changes.csv.gz"
    df = pd.read_csv(combined, compression="gzip")
    changes_df = pd.read_csv(changes_combined, compression="gzip")
    mimic_module = _load_mimic_module()
    tables = _aggregate_all(df, out_dir, mimic_module)
    change_tables = _change_tables(changes_df, out_dir)
    tables.update(change_tables)
    summary_path = out_dir / "summary.json"
    summary = (
        json.loads(summary_path.read_text())
        if summary_path.exists()
        else {
            "config": str(config_path),
            "windows_csv": str(windows_path),
            "windows_total": len(windows),
            "windows_processed": int(df["window_id"].nunique()),
            "scenarios_per_window": 154,
            "rows": int(len(df)),
            "changes": int(len(changes_df)),
            "elapsed_s": None,
            "workers": None,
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
            "identity": {},
            "frozen": {},
            "timing": {},
        }
    )
    summary["rows"] = int(len(df))
    summary["changes"] = int(len(changes_df))
    frozen_path = out_dir / "frozen_params.json"
    if frozen_path.exists():
        summary["frozen"] = json.loads(frozen_path.read_text())
    overall = tables["aggregate_overall"]
    key_numbers: dict[str, Any] = {}
    if not overall.empty:
        for _, row in overall.iterrows():
            key_numbers[f"{row['method']}/{row['mode']}"] = {
                "issued": int(row["count_issued"]),
                "matched": int(row["count_matched"]),
                "reference": int(row["count_reference"]),
                "coverage": row["coverage"],
                "mae": row["mae"],
                "over50": row["over50"],
                "unmatched_accepted": int(row["count_unmatched_accepted"]),
                "review_share": row["review_share"],
            }
    summary["key_numbers"] = key_numbers
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    compact = {
        "config": str(config_path),
        "windows_total": summary.get("windows_total", len(windows)),
        "windows_processed": summary.get("windows_processed"),
        "scenarios_per_window": 154,
        "elapsed_s": summary.get("elapsed_s"),
        "workers": summary.get("workers"),
        "reference_type": "own_clean",
        "reference_note": summary["reference_note"],
        "ppg_only_excluded_from_overall": True,
        "dependence_note": summary["dependence_note"],
        "identity": summary.get("identity", {}),
        "frozen": summary.get("frozen", {}),
        "key_numbers": key_numbers,
    }
    (docs_dir / "summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2) + "\n"
    )
    _write_summary_md(summary, tables, out_dir, docs_dir)
    _plot_threshold(out_dir)
    _plot_changes(out_dir)
    for name in (
        "aggregate_overall",
        "aggregate_by_split",
        "aggregate_by_patient",
        "by_window_mean",
        "by_record_mean",
        "ppg_only_summary",
        "detector_metrics",
        "decision_changes_overall",
        "decision_changes_by_split",
        "decision_changes_by_target",
        "decision_changes_by_patient",
        "decision_changes_by_reason",
        "ppg_reliability",
    ):
        path = out_dir / f"{name}.csv"
        if path.exists():
            shutil.copy2(path, docs_dir / path.name)
    for name in ("threshold_vs_coverage_errors.png", "ppg_changes.png"):
        path = out_dir / name
        if path.exists():
            shutil.copy2(path, docs_dir / name)
    return summary


def run(
    config_path: Path,
    windows_path: Path,
    segments_path: Path,
    out_dir: Path,
    docs_dir: Path,
    workers: int,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "per_window_parts"
    change_parts_dir = out_dir / "change_parts"
    for folder in (parts_dir, change_parts_dir):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    windows = list(csv.DictReader(windows_path.open(newline="")))
    jobs = [
        (row, config, str(parts_dir), str(change_parts_dir), str(segments_path))
        for row in windows
    ]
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
    combined = out_dir / "per_window.csv.gz"
    with gzip.open(combined, "wt", newline="", compresslevel=2) as out:
        writer = csv.DictWriter(
            out, fieldnames=PER_WINDOW_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        for row in windows:
            wid = _window_id(row)
            part = parts_dir / f"{wid}.csv.gz"
            if not part.exists():
                continue
            with gzip.open(part, "rt", newline="") as stream:
                for item in csv.DictReader(stream):
                    writer.writerow(item)
    changes_combined = out_dir / "decision_changes.csv.gz"
    with gzip.open(changes_combined, "wt", newline="", compresslevel=2) as out:
        writer = csv.DictWriter(out, fieldnames=CHANGE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in windows:
            wid = _window_id(row)
            part = change_parts_dir / f"{wid}.csv.gz"
            if not part.exists():
                continue
            with gzip.open(part, "rt", newline="") as stream:
                for item in csv.DictReader(stream):
                    writer.writerow(item)
    shutil.rmtree(parts_dir)
    shutil.rmtree(change_parts_dir)
    df = pd.read_csv(combined, compression="gzip")
    mimic_module = _load_mimic_module()
    tables = _aggregate_all(df, out_dir, mimic_module)
    changes_df = pd.read_csv(changes_combined, compression="gzip")
    change_tables = _change_tables(changes_df, out_dir)
    tables.update(change_tables)
    identity_rows: list[dict[str, Any]] = []
    for result in results:
        identity_rows.extend(result["identity"])
    mimic_module._write_csv(out_dir / "identity_check.csv", identity_rows)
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
    frozen_path = out_dir / "frozen_params.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {}
    overall = tables["aggregate_overall"]
    key_numbers: dict[str, Any] = {}
    if not overall.empty:
        for _, row in overall.iterrows():
            key_numbers[f"{row['method']}/{row['mode']}"] = {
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
        "rejection_modes": list(MODES),
        "ppg_modes": ["off", "on"],
        "detectors": list(METHODS),
        "windows_csv": str(windows_path),
        "windows_total": len(windows),
        "windows_processed": len(results),
        "scenarios_per_window": 154,
        "rows": int(len(df)),
        "changes": int(len(changes_df)),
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
        "frozen": frozen,
        "key_numbers": key_numbers,
        "timing": {
            "elapsed_s": elapsed,
            "per_window_elapsed_s": {r["window_id"]: r["elapsed_s"] for r in results},
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    compact = {
        "config": str(config_path),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_modes": list(MODES),
        "ppg_modes": ["off", "on"],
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
        "frozen": frozen,
        "key_numbers": key_numbers,
    }
    (docs_dir / "summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2) + "\n"
    )
    _write_summary_md(summary, tables, out_dir, docs_dir)
    _plot_threshold(out_dir)
    _plot_changes(out_dir)
    # Компактные агрегаты для docs.
    for name in (
        "aggregate_overall",
        "aggregate_by_split",
        "aggregate_by_patient",
        "by_window_mean",
        "by_record_mean",
        "ppg_only_summary",
        "detector_metrics",
        "decision_changes_overall",
        "decision_changes_by_split",
        "decision_changes_by_target",
        "decision_changes_by_patient",
        "decision_changes_by_reason",
        "ppg_reliability",
    ):
        path = out_dir / f"{name}.csv"
        if path.exists():
            shutil.copy2(path, docs_dir / path.name)
    for name in ("threshold_vs_coverage_errors.png", "ppg_changes.png"):
        path = out_dir / name
        if path.exists():
            shutil.copy2(path, docs_dir / name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--windows", default=str(DEFAULT_WINDOWS))
    parser.add_argument("--segments", default=str(DEFAULT_SEGMENTS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument(
        "--from-existing",
        action="store_true",
        help="только пересобрать агрегаты из per_window.csv.gz и decision_changes.csv.gz",
    )
    args = parser.parse_args()
    if args.from_existing:
        summary = run_from_existing(
            Path(args.config),
            Path(args.windows),
            Path(args.out),
            Path(args.docs),
        )
    else:
        summary = run(
            Path(args.config),
            Path(args.windows),
            Path(args.segments),
            Path(args.out),
            Path(args.docs),
            args.workers,
        )
    print(
        json.dumps(
            {
                "out": args.out,
                "docs": args.docs,
                "windows_processed": summary["windows_processed"],
                "elapsed_s": summary["elapsed_s"],
                "changes": summary["changes"],
                "identity": summary["identity"],
                "key_numbers": summary["key_numbers"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
