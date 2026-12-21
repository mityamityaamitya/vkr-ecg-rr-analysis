#!/usr/bin/env python3
"""Сравнение v2_ecg и v2_ppg на длинных записях MIMIC.

Используются сохранённые потоки пиков results/tables/batch/<segment>.csv.gz
(MIMIC-сегменты) и исходная ЭКГ+PLETH. Сегменты обрабатываются блоками по
600 с с контекстом 5 с; интервал учитывается один раз — по концу в основном
блоке. Сравнение идёт на одних и тех же пиках; сохраняются изменения решений
и причины. Время измеряется.

Пример:
    PYTHONPATH=src python scripts/evaluate_long_mimic.py --workers 8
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
from vkr.evaluation import metric  # noqa: E402
from vkr.evaluation_v2 import flatten_metrics  # noqa: E402
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.ppg import analyze_ppg  # noqa: E402
from vkr.quality import group, quality  # noqa: E402
from vkr.rejection import assess_intervals_for_mode  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_SEGMENTS = ROOT / "results/tables/segments.csv"
DEFAULT_RECORDS = ROOT / "results/tables/records.csv"
DEFAULT_BATCH = ROOT / "results/tables/batch"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/ppg"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/ppg"

METHODS = ("xqrs", "neurokit")
CHANGE_FIELDS = [
    "patient",
    "record",
    "split",
    "segment",
    "fs",
    "method",
    "interval_start",
    "interval_end",
    "duration_ms",
    "ecg_label",
    "ppg_label",
    "legacy_decision",
    "transition",
    "change_type",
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


def _change_type(ecg_label: str, ppg_label: str) -> str:
    ecg_keep = ecg_label == "accept"
    ppg_keep = ppg_label == "accept"
    if ecg_keep and not ppg_keep:
        return "restrict"
    if not ecg_keep and ppg_keep:
        return "permit"
    return "relabel"


def _read_stream(path: Path) -> tuple[dict[str, np.ndarray], dict[str, dict[int, str]]]:
    peaks: dict[str, list[int]] = {method: [] for method in METHODS}
    legacy: dict[str, dict[int, str]] = {method: {} for method in METHODS}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row.get("method", "")
            if method not in peaks:
                continue
            sample = int(row["sample"])
            peaks[method].append(sample)
            legacy[method][sample] = row.get("decision", "")
    arrays = {
        method: np.asarray(sorted(values), dtype=int)
        for method, values in peaks.items()
    }
    return arrays, legacy


def process_segment(
    job: tuple[dict[str, Any], dict[str, Any], str, str, int, int],
) -> dict[str, Any]:
    seg, config, batch_dir, change_parts_dir, chunk_s, context_s = job
    t0 = time.perf_counter()
    fs = int(seg["fs"])
    n = int(seg["n"])
    offset = int(seg["offset"])
    segment = seg["segment"]
    record = seg["record"]
    patient = seg["patient"]
    _, split = group(patient, str(config.get("development", "p000107")))
    stream_path = Path(batch_dir) / f"{segment}.csv.gz"
    if not stream_path.exists():
        return {
            "segment": segment,
            "record": record,
            "patient": patient,
            "split": split,
            "fs": fs,
            "n": n,
            "elapsed_s": time.perf_counter() - t0,
            "skipped": "no_stream",
            "rows": [],
            "n_changes": 0,
        }
    peaks_abs, legacy_map = _read_stream(stream_path)
    if not any(len(peaks_abs[method]) for method in METHODS):
        return {
            "segment": segment,
            "record": record,
            "patient": patient,
            "split": split,
            "fs": fs,
            "n": n,
            "elapsed_s": time.perf_counter() - t0,
            "skipped": "no_peaks",
            "rows": [],
            "n_changes": 0,
        }
    p = rejection_params(config)
    chunk_n = max(1, int(chunk_s * fs))
    context_n = max(0, int(context_s * fs))
    change_path = Path(change_parts_dir) / f"{segment}.csv.gz"
    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for method in METHODS:
        summary[method] = {
            "patient": patient,
            "record": record,
            "split": split,
            "segment": segment,
            "fs": fs,
            "method": method,
            "version": "v2",
            "threshold": float(rejection_params(config)["accept_threshold"]),
            "rejection_mode": "v2_ecg|v2_ppg",
            "ppg_mode": "off|on",
            "detector": method,
            "n_peaks": int(len(peaks_abs[method])),
            "n_intervals": 0,
            "ecg_accept": 0,
            "ecg_reject": 0,
            "ecg_review": 0,
            "ppg_accept": 0,
            "ppg_reject": 0,
            "ppg_review": 0,
            "legacy_accept": 0,
            "legacy_reject": 0,
            "legacy_other": 0,
            "ppg_available_intervals": 0,
            "ppg_global_available_chunks": 0,
            "chunks": 0,
            "assigned_fraction_sum": 0.0,
            "delay_consistency_sum": 0.0,
            "delay_mad_sum": 0.0,
            "delay_mad_count": 0,
            "sign_plus": 0,
            "sign_minus": 0,
            "sign_zero": 0,
            "reason_ok": 0,
            "reason_unreliable": 0,
            "reason_other": 0,
        }
    n_changes = 0
    with gzip.open(change_path, "wt", newline="", compresslevel=2) as change_stream:
        change_writer = csv.DictWriter(
            change_stream, fieldnames=CHANGE_FIELDS, extrasaction="ignore"
        )
        change_writer.writeheader()
        for c0 in range(0, n, chunk_n):
            c1 = min(n, c0 + chunk_n)
            read_start = max(0, c0 - context_n)
            read_stop = min(n, c1 + context_n)
            if read_stop - read_start < 2:
                continue
            x = read(Path(seg["path"]), read_start, read_stop, ["II", "PLETH"])
            if x.ndim < 2 or x.shape[1] < 2 or len(x) < 2:
                continue
            ppg_ok = bool(quality(x[:, 1], fs, 1, config)["category"] == "clean")
            chunk_start_rel = c0 - read_start
            chunk_end_rel = c1 - read_start
            peaks_rel: dict[str, np.ndarray] = {}
            for method in METHODS:
                local = peaks_abs[method] - offset
                mask = (local >= read_start) & (local < read_stop)
                peaks_rel[method] = local[mask] - read_start
            for method in METHODS:
                pred = peaks_rel[method]
                if len(pred) < 2:
                    continue
                other = peaks_rel["neurokit" if method == "xqrs" else "xqrs"]
                results_ecg = assess_intervals_for_mode(
                    x,
                    pred,
                    fs,
                    "v2_ecg",
                    config,
                    other_peaks=other if len(other) else None,
                    breaks=None,
                    ppg_ok=False,
                )
                ppg_info = analyze_ppg(x, pred, fs, p, ppg_ok)
                if ppg_info["available"]:
                    results_ppg = assess_intervals_for_mode(
                        x,
                        pred,
                        fs,
                        "v2_ppg",
                        config,
                        other_peaks=other if len(other) else None,
                        breaks=None,
                        ppg_ok=ppg_ok,
                    )
                else:
                    results_ppg = results_ecg
                ppg_by_end = {int(r.end): r for r in results_ppg}
                s = summary[method]
                s["chunks"] += 1
                if ppg_info["available"]:
                    s["ppg_global_available_chunks"] += 1
                s["assigned_fraction_sum"] += float(ppg_info["assigned_fraction"])
                s["delay_consistency_sum"] += float(ppg_info["delay_consistency"])
                if ppg_info["delay_mad_s"] is not None:
                    s["delay_mad_sum"] += float(ppg_info["delay_mad_s"])
                    s["delay_mad_count"] += 1
                sign = int(ppg_info["sign"])
                if sign > 0:
                    s["sign_plus"] += 1
                elif sign < 0:
                    s["sign_minus"] += 1
                else:
                    s["sign_zero"] += 1
                reason = str(ppg_info["reason"])
                if reason == "ok":
                    s["reason_ok"] += 1
                elif reason == "unreliable":
                    s["reason_unreliable"] += 1
                else:
                    s["reason_other"] += 1
                for ecg_result in results_ecg:
                    if not (chunk_start_rel <= ecg_result.end < chunk_end_rel):
                        continue
                    ppg_result = ppg_by_end.get(int(ecg_result.end))
                    if ppg_result is None:
                        continue
                    s["n_intervals"] += 1
                    ecg_label = ecg_result.decision.label
                    ppg_label = ppg_result.decision.label
                    s[f"ecg_{ecg_label}"] += 1
                    s[f"ppg_{ppg_label}"] += 1
                    if ppg_result.ppg_available:
                        s["ppg_available_intervals"] += 1
                    end_abs = offset + read_start + int(ecg_result.end)
                    legacy_decision = legacy_map[method].get(end_abs, "")
                    if legacy_decision == "accept":
                        s["legacy_accept"] += 1
                    elif legacy_decision in ("", "start_or_gap"):
                        s["legacy_other"] += 1
                    else:
                        s["legacy_reject"] += 1
                    if ecg_label == ppg_label:
                        continue
                    extra = ppg_result.features.extra
                    change = {
                        "patient": patient,
                        "record": record,
                        "split": split,
                        "segment": segment,
                        "fs": fs,
                        "method": method,
                        "interval_start": read_start + int(ecg_result.start),
                        "interval_end": read_start + int(ecg_result.end),
                        "duration_ms": float(ecg_result.duration_s * 1000.0),
                        "ecg_label": ecg_label,
                        "ppg_label": ppg_label,
                        "legacy_decision": legacy_decision,
                        "transition": f"{ecg_label}->{ppg_label}",
                        "change_type": _change_type(ecg_label, ppg_label),
                        "ecg_reasons": "|".join(ecg_result.decision.reasons),
                        "ppg_reasons": "|".join(ppg_result.decision.reasons),
                        "ppg_available": bool(ppg_result.ppg_available),
                        "ppg_consistent": ppg_result.features.ppg_consistent,
                        "ppg_delay_s": extra.get("ppg_delay_s"),
                        "ppg_assigned_fraction": extra.get("ppg_assigned_fraction"),
                        "ppg_delay_consistency": extra.get("ppg_delay_consistency"),
                        "ppg_delay_mad_s": extra.get("ppg_delay_mad_s"),
                        "ppg_sign": extra.get("ppg_sign"),
                        "ppg_reason": extra.get("ppg_reason"),
                    }
                    change_writer.writerow(change)
                    n_changes += 1
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        s = summary[method]
        chunks = max(1, int(s["chunks"]))
        s["mean_assigned_fraction"] = s["assigned_fraction_sum"] / chunks
        s["mean_delay_consistency"] = s["delay_consistency_sum"] / chunks
        s["mean_delay_mad_s"] = (
            s["delay_mad_sum"] / s["delay_mad_count"] if s["delay_mad_count"] else None
        )
        s.update(
            flatten_metrics(
                {
                    "ppg_global_available_share": metric(
                        int(s["ppg_global_available_chunks"]), int(s["chunks"])
                    ),
                    "ppg_available_interval_share": metric(
                        int(s["ppg_available_intervals"]), int(s["n_intervals"])
                    ),
                }
            )
        )
        s["elapsed_s"] = time.perf_counter() - t0
        rows.append(s)
    return {
        "segment": segment,
        "record": record,
        "patient": patient,
        "split": split,
        "fs": fs,
        "n": n,
        "elapsed_s": time.perf_counter() - t0,
        "skipped": "",
        "rows": rows,
        "n_changes": n_changes,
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


def _aggregate(
    summary_rows: list[dict[str, Any]],
    changes: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    df = pd.DataFrame(summary_rows)
    tables: dict[str, Any] = {}
    if not df.empty:
        # Суммы по записям/пациентам/общему.
        sum_cols = [
            "n_peaks",
            "n_intervals",
            "ecg_accept",
            "ecg_reject",
            "ecg_review",
            "ppg_accept",
            "ppg_reject",
            "ppg_review",
            "legacy_accept",
            "legacy_reject",
            "legacy_other",
            "ppg_available_intervals",
            "ppg_global_available_chunks",
            "chunks",
        ]
        for name, keys in {
            "long_aggregate_overall": ["method"],
            "long_aggregate_by_split": ["split", "method"],
            "long_aggregate_by_patient": ["split", "patient", "method"],
            "long_aggregate_by_record": ["split", "patient", "record", "method"],
        }.items():
            grouped = df.groupby(keys, dropna=False, sort=True)
            rows: list[dict[str, Any]] = []
            for key, group in grouped:
                if not isinstance(key, tuple):
                    key = (key,)
                base = dict(zip(keys, key))
                row: dict[str, Any] = {
                    **base,
                    "n_segments": int(len(group)),
                    "n_records": int(group["record"].nunique()),
                }
                for col in sum_cols:
                    row[col] = int(group[col].sum())
                metrics = {
                    "ppg_available_interval_share": metric(
                        row["ppg_available_intervals"], row["n_intervals"]
                    ),
                    "ppg_global_available_share": metric(
                        row["ppg_global_available_chunks"], row["chunks"]
                    ),
                    "ecg_accept_share": metric(row["ecg_accept"], row["n_intervals"]),
                    "ppg_accept_share": metric(row["ppg_accept"], row["n_intervals"]),
                    "ecg_review_share": metric(row["ecg_review"], row["n_intervals"]),
                    "ppg_review_share": metric(row["ppg_review"], row["n_intervals"]),
                    "legacy_accept_share": metric(
                        row["legacy_accept"],
                        row["legacy_accept"] + row["legacy_reject"],
                    ),
                }
                row.update(flatten_metrics(metrics))
                row["mean_assigned_fraction"] = float(
                    pd.to_numeric(
                        group["mean_assigned_fraction"], errors="coerce"
                    ).mean()
                )
                row["mean_delay_consistency"] = float(
                    pd.to_numeric(
                        group["mean_delay_consistency"], errors="coerce"
                    ).mean()
                )
                row["mean_delay_mad_s"] = float(
                    pd.to_numeric(group["mean_delay_mad_s"], errors="coerce").mean()
                )
                rows.append(row)
            table = pd.DataFrame(rows)
            table.to_csv(out_dir / f"{name}.csv", index=False)
            tables[name] = table
    if not changes.empty:
        changes = changes.copy()
        specs = {
            "long_changes_overall": ["method", "transition", "change_type"],
            "long_changes_by_split": ["split", "method", "transition", "change_type"],
            "long_changes_by_patient": [
                "split",
                "patient",
                "method",
                "transition",
                "change_type",
            ],
            "long_changes_by_record": [
                "split",
                "patient",
                "record",
                "method",
                "transition",
                "change_type",
            ],
        }
        for name, keys in specs.items():
            grouped = changes.groupby(keys, dropna=False, sort=True)
            rows = []
            for key, group in grouped:
                if not isinstance(key, tuple):
                    key = (key,)
                rows.append(
                    {
                        **dict(zip(keys, key)),
                        "n_changes": int(len(group)),
                        "n_segments": int(group["segment"].nunique()),
                        "n_records": int(group["record"].nunique()),
                    }
                )
            table = pd.DataFrame(rows)
            table.to_csv(out_dir / f"{name}.csv", index=False)
            tables[name] = table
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
                "method",
                "transition",
                "change_type",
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
                        "n_segments": int(group["segment"].nunique()),
                    }
                )
        reason_table = pd.DataFrame(reason_rows)
        reason_table.to_csv(out_dir / "long_changes_by_reason.csv", index=False)
        tables["long_changes_by_reason"] = reason_table
    return tables


def _write_summary_md(
    summary: dict[str, Any],
    tables: dict[str, Any],
    out_dir: Path,
    docs_dir: Path,
) -> None:
    lines = [
        "# PPG и порог: длинные записи MIMIC",
        "",
        "Сравнение v2_ecg и v2_ppg на одних сохранённых пиках и исходной "
        "ЭКГ+PLETH. Сегменты обработаны блоками с контекстом; интервал "
        "учитывается один раз по концу в основном блоке. Истинной разметки RR "
        "нет, поэтому показаны решения и изменения решений, а не точность. "
        "review не считается выданным: issued = accept, proposed = все "
        "интервалы. Пропущенные сегменты — с пустым потоком пиков (нет "
        "найденных ударов), интервалов для сравнения в них нет.",
        "",
        f"Записей: {summary['records']}; сегментов: {summary['segments']}; "
        f"обработано сегментов: {summary['segments_processed']}; "
        f"пропущено (пустой поток пиков): {summary['segments_skipped']}; "
        f"время: {summary['elapsed_s']:.1f} с, workers={summary['workers']}, "
        f"блок {summary['chunk_s']} с, контекст {summary['context_s']} с.",
        "",
        "## Общая оценка",
        "",
        "| Метод | Интервалов | v2_ecg accept | v2_ecg review | v2_ppg accept | v2_ppg review | PPG доступна (интервалы) | legacy accept |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = tables.get("long_aggregate_overall")
    if overall is not None and not overall.empty:
        for _, r in overall.iterrows():
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    r["method"],
                    int(r["n_intervals"]),
                    r["ecg_accept_share"],
                    r["ecg_review_share"],
                    r["ppg_accept_share"],
                    r["ppg_review_share"],
                    r["ppg_available_interval_share"],
                    r["legacy_accept_share"],
                )
            )
    lines += [
        "",
        "## Изменения решений v2_ecg -> v2_ppg",
        "",
        "| Метод | Переход | Тип | Изменений | Сегментов | Записей |",
        "|---|---|---|---:|---:|---:|",
    ]
    changes = tables.get("long_changes_overall")
    if changes is not None and not changes.empty:
        for _, r in changes.iterrows():
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    r["method"],
                    r["transition"],
                    r["change_type"],
                    int(r["n_changes"]),
                    int(r["n_segments"]),
                    int(r["n_records"]),
                )
            )
    lines += [
        "",
        "## По пациентам",
        "",
        "| Split | Пациент | Метод | Интервалов | v2_ecg accept | v2_ppg accept | PPG доступна |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    by_patient = tables.get("long_aggregate_by_patient")
    if by_patient is not None and not by_patient.empty:
        for _, r in by_patient.iterrows():
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    r["split"],
                    r["patient"],
                    r["method"],
                    int(r["n_intervals"]),
                    r["ecg_accept_share"],
                    r["ppg_accept_share"],
                    r["ppg_available_interval_share"],
                )
            )
    text = "\n".join(lines) + "\n"
    (out_dir / "long_summary.md").write_text(text)
    (docs_dir / "long_summary.md").write_text(text)


def run(
    config_path: Path,
    segments_path: Path,
    records_path: Path,
    batch_dir: Path,
    out_dir: Path,
    docs_dir: Path,
    workers: int,
    chunk_s: int,
    context_s: int,
    max_segments: int | None,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    change_parts_dir = out_dir / "long_change_parts"
    if change_parts_dir.exists():
        shutil.rmtree(change_parts_dir)
    change_parts_dir.mkdir(parents=True)
    records = list(csv.DictReader(records_path.open(newline="")))
    eligible = {r["record"] for r in records if r["eligible"] == "True"}
    segments = [
        s
        for s in csv.DictReader(segments_path.open(newline=""))
        if s["record"] in eligible and s["status"] in ("ok", "partial")
    ]
    segments.sort(key=lambda s: int(s["n"]), reverse=True)
    if max_segments is not None:
        segments = segments[:max_segments]
    jobs = [
        (
            s,
            config,
            str(batch_dir),
            str(change_parts_dir),
            chunk_s,
            context_s,
        )
        for s in segments
    ]
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(process_segment, jobs, chunksize=1):
                results.append(result)
    else:
        for job in jobs:
            results.append(process_segment(job))
    elapsed = time.perf_counter() - t0
    summary_rows: list[dict[str, Any]] = []
    for result in results:
        summary_rows.extend(result["rows"])
    _write_csv(out_dir / "long_summary.csv", summary_rows)
    changes_path = out_dir / "long_changes.csv.gz"
    with gzip.open(changes_path, "wt", newline="", compresslevel=2) as out:
        writer = csv.DictWriter(out, fieldnames=CHANGE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for seg in segments:
            part = change_parts_dir / f"{seg['segment']}.csv.gz"
            if not part.exists():
                continue
            with gzip.open(part, "rt", newline="") as stream:
                for item in csv.DictReader(stream):
                    writer.writerow(item)
    shutil.rmtree(change_parts_dir)
    changes = pd.read_csv(changes_path, compression="gzip")
    tables = _aggregate(summary_rows, changes, out_dir)
    per_record_elapsed: dict[str, float] = {}
    for result in results:
        rec = result["record"]
        per_record_elapsed[rec] = per_record_elapsed.get(rec, 0.0) + float(
            result["elapsed_s"]
        )
    summary = {
        "config": str(config_path),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_modes": ["v2_ecg", "v2_ppg"],
        "ppg_modes": ["off", "on"],
        "detectors": list(METHODS),
        "segments_csv": str(segments_path),
        "batch_dir": str(batch_dir),
        "records": len({s["record"] for s in segments}),
        "segments": len(segments),
        "segments_processed": sum(1 for r in results if not r["skipped"]),
        "segments_skipped": sum(1 for r in results if r["skipped"]),
        "chunk_s": chunk_s,
        "context_s": context_s,
        "elapsed_s": elapsed,
        "workers": workers,
        "changes": int(len(changes)),
        "timing": {
            "elapsed_s": elapsed,
            "per_record_elapsed_s": per_record_elapsed,
            "per_segment_elapsed_s": {r["segment"]: r["elapsed_s"] for r in results},
        },
        "note": (
            "Истинной разметки RR на длинных записях MIMIC нет; сравнение "
            "показывает изменения решений v2_ecg -> v2_ppg на одних пиках."
        ),
        "skipped_note": (
            "Пропущенные сегменты — с пустым потоком пиков (нет найденных "
            "ударов), интервалов для сравнения в них нет."
        ),
        "review_note": (
            "review не считается выданным: issued = accept, proposed = все интервалы."
        ),
    }
    (out_dir / "long_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    compact = {
        "config": str(config_path),
        "legacy_threshold": float(config["threshold"]),
        "v2_threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_modes": ["v2_ecg", "v2_ppg"],
        "ppg_modes": ["off", "on"],
        "detectors": list(METHODS),
        "records": summary["records"],
        "segments": summary["segments"],
        "segments_processed": summary["segments_processed"],
        "segments_skipped": summary["segments_skipped"],
        "chunk_s": chunk_s,
        "context_s": context_s,
        "elapsed_s": elapsed,
        "workers": workers,
        "changes": summary["changes"],
        "note": summary["note"],
        "skipped_note": summary["skipped_note"],
        "review_note": summary["review_note"],
    }
    (docs_dir / "long_summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2) + "\n"
    )
    _write_summary_md(summary, tables, out_dir, docs_dir)
    for name in (
        "long_aggregate_overall",
        "long_aggregate_by_split",
        "long_aggregate_by_patient",
        "long_aggregate_by_record",
        "long_changes_overall",
        "long_changes_by_split",
        "long_changes_by_patient",
        "long_changes_by_reason",
    ):
        path = out_dir / f"{name}.csv"
        if path.exists():
            shutil.copy2(path, docs_dir / path.name)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--segments", default=str(DEFAULT_SEGMENTS))
    parser.add_argument("--records", default=str(DEFAULT_RECORDS))
    parser.add_argument("--batch", default=str(DEFAULT_BATCH))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument("--chunk-s", type=int, default=600)
    parser.add_argument("--context-s", type=int, default=5)
    parser.add_argument("--max-segments", type=int, default=None)
    args = parser.parse_args()
    summary = run(
        Path(args.config),
        Path(args.segments),
        Path(args.records),
        Path(args.batch),
        Path(args.out),
        Path(args.docs),
        args.workers,
        args.chunk_s,
        args.context_s,
        args.max_segments,
    )
    print(
        json.dumps(
            {
                "out": args.out,
                "docs": args.docs,
                "records": summary["records"],
                "segments": summary["segments"],
                "segments_processed": summary["segments_processed"],
                "elapsed_s": summary["elapsed_s"],
                "changes": summary["changes"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
