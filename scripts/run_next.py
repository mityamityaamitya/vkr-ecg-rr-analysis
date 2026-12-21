#!/usr/bin/env python3
"""Единый воспроизводимый запуск этапа 2 (сравнение правил и порогов).

Подкоманды: apnea, synthetic, mimic, long, threshold, all.
Все результаты пишутся только в results/next/<run_id>/; старые результаты
(results/v2, results/tables, docs/results) не изменяются. Завершённый прогон
не перезаписывается без явного --force.

Пример:
    PYTHONPATH=src python scripts/run_next.py all --run-id 20261220-next --workers 8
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.config import config_hash, load_config, validate_config  # noqa: E402
from vkr.data import header, qrs, read  # noqa: E402
from vkr.detection import detect, intervals  # noqa: E402
from vkr.evaluation_v2 import metrics_from_counts  # noqa: E402
from vkr.interval_rejection import _assess_core, rejection_params  # noqa: E402
from vkr.manifest import collect_versions, git_head  # noqa: E402
from vkr.next_eval import (  # noqa: E402
    MODES,
    aggregate_counts_rows,
    canonical_mode,
    classify_interval,
    evaluate_many_stages,
    evaluate_stages_with_losses,
    flatten_counts_metrics,
    interval_truth,
    labels_for_mode_threshold,
    make_regular_ecg,
    masks_from_labels,
    sha256_file,
    tree_hash,
    write_csv,
    write_json,
)
from vkr.noise import variants_v2  # noqa: E402
from vkr.ppg import analyze_ppg  # noqa: E402
from vkr.quality import group, quality  # noqa: E402
from vkr.rejection import (  # noqa: E402
    assess,
    mode_ppg_mode,
)

DEFAULT_CONFIG = ROOT / "configs/next.json"
DEFAULT_PROTOCOL = ROOT / "docs/experiment-protocol-next.md"
DEFAULT_RESULTS_ROOT = ROOT / "results/next"
DEFAULT_RUN_ID = "20261220-next"
DEFAULT_DATA = ROOT.parent / "data"
DEFAULT_V2 = ROOT / "results/v2/20261219-v2"
DEFAULT_TABLES = DEFAULT_V2 / "baseline/tables"
DEFAULT_WINDOWS = DEFAULT_V2 / "noise/windows.csv"
DEFAULT_SEGMENTS = DEFAULT_TABLES / "segments.csv"
DEFAULT_RECORDS = DEFAULT_TABLES / "records.csv"
DEFAULT_BATCH = DEFAULT_TABLES / "batch"
DEFAULT_OLD_RESULTS = [
    ROOT / "results/v2/20261219-v2",
    ROOT / "results/tables",
    ROOT / "docs/results",
    ROOT / "configs/v2.json",
    ROOT / "docs/todo-audit.md",
]
APNEA_CONTROL = {
    ("neurokit", "legacy", 0.65): (0.7627, 0.01089),
    ("neurokit", "v2_auto", 0.60): (0.8190, 0.00818),
    ("neurokit", "v2_auto", 0.65): (0.7403, 0.00764),
    ("neurokit", "v2_auto", 0.75): (0.4782, 0.00612),
    ("xqrs", "legacy", 0.65): (0.3649, 0.07117),
    ("xqrs", "v2_auto", 0.65): (0.3632, 0.02484),
    ("xqrs", "v2_auto", 0.75): (0.2307, 0.02893),
}
APNEA_REFERENCE = 2270372
SELECTED_RECORDS = ("x02", "x18", "x24", "a11", "a04")


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"не удалось загрузить {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_key(mode: str, threshold: float) -> str:
    return f"{mode}@{float(threshold):.2f}"


def _read_stream(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def _mode_meta(mode: str, config: dict[str, Any], method: str) -> dict[str, Any]:
    canonical = canonical_mode(mode)
    if canonical == "no_rejection":
        return {
            "version": "no_rejection",
            "rejection_mode": "no_rejection",
            "ppg_mode": "off",
            "detector": method,
        }
    if canonical == "legacy":
        return {
            "version": "legacy",
            "rejection_mode": "legacy",
            "ppg_mode": "off",
            "detector": method,
        }
    return {
        "version": "v2",
        "rejection_mode": canonical,
        "ppg_mode": mode_ppg_mode(canonical),
        "detector": method,
    }


def _binding_component(
    reasons: tuple[str, ...], score: float | None, legacy_score: float | None
) -> str:
    if score is None:
        return "none"
    rs = set(reasons)
    if rs & {"flat", "near_constant", "low_variability", "saturation"}:
        return "signal"
    if rs & {"internal_candidate", "extra_peak"}:
        return "candidate_or_extra"
    if rs & {
        "near_double_rr",
        "detector_disagreement",
        "short_pair_sum",
        "neighbor_deficit",
    }:
        return "rhythm"
    if "weak_internal_candidate" in rs:
        return "weak_candidate"
    if rs & {"ppg_inconsistent", "ppg_missed_pulse"}:
        return "ppg"
    if "edge_peak" in rs:
        return "edge"
    if legacy_score is not None and abs(float(score) - float(legacy_score)) < 1e-9:
        return "legacy_score"
    return "other"


# ---------------------------------------------------------------------------
# Apnea-ECG
# ---------------------------------------------------------------------------


def _apnea_features(
    name: str,
    config: dict[str, Any],
    data_dir: Path,
    tables_dir: Path,
) -> tuple[int, np.ndarray, dict[str, list[dict[str, str]]], dict[str, dict[int, Any]]]:
    p = data_dir / name
    fs, n, _ = header(p)
    stream = _read_stream(tables_dir / "batch" / f"{name}.csv.gz")
    by_method = {
        method: [row for row in stream if row["method"] == method]
        for method in ("xqrs", "neurokit")
    }
    ref = qrs(p)
    w = fs * int(config["seconds"])
    context = int(config["context_s"]) * fs
    v2_by_method: dict[str, dict[int, Any]] = {"xqrs": {}, "neurokit": {}}
    all_peaks = {
        method: np.array([int(row["sample"]) for row in rows], dtype=int)
        for method, rows in by_method.items()
    }
    for start in range(0, n, 20 * w):
        stop = min(n, start + 20 * w)
        a = max(0, start - context)
        b = min(n, stop + context)
        x = read(p, a, b, ["ECG"])
        local: dict[str, np.ndarray] = {}
        for method in ("xqrs", "neurokit"):
            peaks = all_peaks[method]
            in_chunk = peaks[(peaks >= start) & (peaks < stop)]
            before = peaks[peaks < start]
            if len(before) and int(before[-1]) >= a:
                in_chunk = np.r_[int(before[-1]), in_chunk]
            local[method] = in_chunk - a
        for method in ("xqrs", "neurokit"):
            peaks_local = local[method]
            if len(peaks_local) < 2:
                continue
            other = local["neurokit" if method == "xqrs" else "xqrs"]
            core, _ = _assess_core(
                x,
                peaks_local,
                fs,
                config,
                other_peaks=other,
                breaks=None,
                ppg_ok=False,
                ppg_requested=False,
            )
            for item in core:
                end_abs = a + int(item.end)
                if start <= end_abs < stop:
                    v2_by_method[method][end_abs] = item
    return fs, ref, by_method, v2_by_method


def apnea_process_record(job: tuple[Any, ...]) -> dict[str, Any]:
    name, config, data_dir, tables_dir, out_dir, grid = job
    t0 = time.perf_counter()
    fs, ref, by_method, v2_by_method = _apnea_features(
        name, config, Path(data_dir), Path(tables_dir)
    )
    params = rejection_params(config)
    base_threshold = float(params.get("accept_threshold", 0.75))
    tolerance_ms = float(config["tolerance_ms"])
    rows_out: list[dict[str, Any]] = []
    reason_rows: list[dict[str, Any]] = []
    hist_rows: list[dict[str, Any]] = []
    for method in ("xqrs", "neurokit"):
        mrows = by_method[method]
        peaks = np.array([int(row["sample"]) for row in mrows], dtype=int)
        n_int = max(0, len(peaks) - 1)
        proposed = np.zeros(n_int, dtype=bool)
        reasons_all: list[tuple[str, ...]] = [() for _ in range(n_int)]
        scores_all: list[float | None] = [None] * n_int
        legacy_all: list[float | None] = [None] * n_int
        for j in range(1, len(mrows)):
            row = mrows[j]
            if row["rr_ms"] == "":
                continue
            i = j - 1
            proposed[i] = True
            end = int(row["sample"])
            item = v2_by_method[method].get(end)
            if item is not None:
                reasons_all[i] = tuple(item.reasons)
                scores_all[i] = item.score
                legacy_all[i] = item.legacy_score
            else:
                reasons_all[i] = ("insufficient_context",)
                scores_all[i] = None
            if legacy_all[i] is None and row["score"] not in ("", "None", "nan"):
                legacy_all[i] = float(row["score"])
        ix = np.flatnonzero(proposed)
        rr = 1000.0 * np.diff(peaks)[ix] / fs if len(ix) else np.array([])
        reasons_ix = [reasons_all[i] for i in ix]
        scores_ix = [scores_all[i] for i in ix]
        legacy_ix = [legacy_all[i] for i in ix]
        stages: dict[str, dict[str, np.ndarray]] = {}
        stage_meta: dict[str, tuple[str, float]] = {}
        sk = stage_key("no_rejection", 0.0)
        stages[sk] = masks_from_labels(np.full(len(ix), "accept", dtype=object))
        stage_meta[sk] = ("no_rejection", 0.0)
        for t in grid:
            labels = labels_for_mode_threshold(
                "legacy", reasons_ix, legacy_ix, params, t
            )
            sk = stage_key("legacy", t)
            stages[sk] = masks_from_labels(labels)
            stage_meta[sk] = ("legacy", t)
        base_auto = labels_for_mode_threshold(
            "v2_auto", reasons_ix, scores_ix, params, base_threshold
        )
        for mode in ("v2_ecg", "v2_ppg", "v2_auto"):
            for t in grid:
                labels = labels_for_mode_threshold(
                    mode,
                    reasons_ix,
                    scores_ix,
                    params,
                    t,
                    base_labels=base_auto if mode == "v2_auto" else None,
                    ppg_requested=(mode == "v2_ppg"),
                    ppg_available=False,
                    ppg_influenced=False,
                )
                sk = stage_key(mode, t)
                stages[sk] = masks_from_labels(labels)
                stage_meta[sk] = (mode, t)
        baseline_keeps = {
            "no_rejection": np.ones(len(ix), dtype=bool),
            "legacy@0.65": stages[stage_key("legacy", 0.65)]["keep"],
            "v2_auto@0.75": stages[stage_key("v2_auto", 0.75)]["keep"],
        }
        breaks = max(0, len(peaks) - 1) - int(proposed.sum())
        result = evaluate_stages_with_losses(
            ref,
            peaks,
            fs,
            ix,
            rr,
            stages,
            complete=True,
            tolerance_ms=tolerance_ms,
            breaks=breaks,
            baseline_keeps=baseline_keeps,
        )
        for sk, (mode, t) in stage_meta.items():
            st = result["stages"][sk]
            counts = st["counts"]
            row: dict[str, Any] = {
                "record": name,
                "method": method,
                "mode": mode,
                "threshold": t,
                **_mode_meta(mode, config, method),
                "n_peaks": int(len(peaks)),
                "n_proposed": int(len(ix)),
                "breaks": int(breaks),
                "reference": int(counts["reference"]),
            }
            row.update(flatten_counts_metrics(counts))
            for base_name, loss in st["losses"].items():
                for cls in ("removed", "correct", "wrong", "unknown"):
                    row[f"loss_vs_{base_name}_{cls}"] = int(loss[cls])
            rows_out.append(row)
        # Считаем причины именно того решения, которое попало в таблицу.
        for t in (0.60, 0.65, 0.75):
            for mode in MODES:
                if mode == "no_rejection":
                    continue
                masks = stages[stage_key(mode, t)]
                counts_reason: Counter[str] = Counter()
                for k in np.flatnonzero(~masks["keep"]):
                    if mode == "legacy":
                        reason = (
                            "insufficient_context"
                            if masks["review"][k]
                            else "below_legacy_threshold"
                        )
                        counts_reason[reason] += 1
                    elif reasons_ix[k]:
                        counts_reason.update(reasons_ix[k])
                    elif scores_ix[k] is None:
                        counts_reason["insufficient_context"] += 1
                    elif masks["review"][k]:
                        counts_reason["borderline_score"] += 1
                    else:
                        counts_reason["below_reject_threshold"] += 1
                for reason, count in counts_reason.items():
                    reason_rows.append(
                        {
                            "record": name,
                            "method": method,
                            "mode": mode,
                            "threshold": t,
                            "reason": reason,
                            "count": int(count),
                        }
                    )
        # Распределение оценок v2.
        bins = np.linspace(0.0, 1.0, 21)
        for k in range(20):
            lo, hi = float(bins[k]), float(bins[k + 1])
            count = sum(1 for s in scores_ix if s is not None and lo <= float(s) < hi)
            hist_rows.append(
                {
                    "record": name,
                    "method": method,
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": int(count),
                }
            )
        hist_rows.append(
            {
                "record": name,
                "method": method,
                "bin_low": "none",
                "bin_high": "none",
                "count": int(sum(1 for s in scores_ix if s is None)),
            }
        )
        if name == "x02":
            ok, error = interval_truth(ref, peaks, fs, ix, rr, tolerance_ms)
            dec_legacy_065 = labels_for_mode_threshold(
                "legacy", reasons_ix, legacy_ix, params, 0.65
            )
            dec_auto_065 = labels_for_mode_threshold(
                "v2_auto", reasons_ix, scores_ix, params, 0.65, base_labels=base_auto
            )
            dec_ecg_065 = labels_for_mode_threshold(
                "v2_ecg", reasons_ix, scores_ix, params, 0.65
            )
            dec_ppg_065 = labels_for_mode_threshold(
                "v2_ppg", reasons_ix, scores_ix, params, 0.65, ppg_requested=True
            )
            detail: list[dict[str, Any]] = []
            for k, i in enumerate(ix):
                end_sample = int(peaks[i + 1])
                item = v2_by_method[method].get(end_sample)
                features = item.features if item is not None else None
                extra = features.extra if features is not None else {}
                detail.append(
                    {
                        "record": name,
                        "method": method,
                        "end_sample": end_sample,
                        "rr_ms": float(rr[k]),
                        "legacy_score": legacy_ix[k],
                        "score": scores_ix[k],
                        "reasons": "|".join(reasons_ix[k]),
                        "binding_component": _binding_component(
                            reasons_ix[k], scores_ix[k], legacy_ix[k]
                        ),
                        "duration_s": (
                            float(features.duration_s) if features is not None else None
                        ),
                        "rr_ratio_to_median": (
                            features.rr_ratio_to_median
                            if features is not None
                            else None
                        ),
                        "local_median_rr_s": (
                            features.local_median_rr_s if features is not None else None
                        ),
                        "neighbor_count": (
                            features.neighbor_count if features is not None else None
                        ),
                        "near_double_rr": (
                            features.near_double_rr if features is not None else None
                        ),
                        "detector_disagreement": (
                            features.detector_disagreement
                            if features is not None
                            else None
                        ),
                        "internal_candidates": (
                            features.internal_candidates
                            if features is not None
                            else None
                        ),
                        "extra_peak_score": (
                            features.extra_peak_score if features is not None else None
                        ),
                        "ppg_available": (
                            features.ppg_available if features is not None else None
                        ),
                        "ppg_influenced": (
                            features.ppg_influenced if features is not None else None
                        ),
                        "edge_peak": extra.get("edge_peak"),
                        "legacy_reasons": extra.get("legacy_reasons"),
                        "scale": extra.get("scale"),
                        "features_json": (
                            json.dumps(
                                asdict(features),
                                ensure_ascii=False,
                                default=str,
                            )
                            if features is not None
                            else ""
                        ),
                        "decision_legacy_065": str(dec_legacy_065[k]),
                        "decision_v2_auto_075": str(base_auto[k]),
                        "decision_v2_auto_065": str(dec_auto_065[k]),
                        "decision_v2_ecg_065": str(dec_ecg_065[k]),
                        "decision_v2_ppg_065": str(dec_ppg_065[k]),
                        "ok": bool(ok[k]),
                        "error_ms": (
                            float(error[k]) if np.isfinite(error[k]) else None
                        ),
                        "loss_class": classify_interval(bool(ok[k]), float(error[k])),
                    }
                )
            write_csv(Path(out_dir) / f"x02_detail_{method}.csv", detail)
    return {
        "record": name,
        "rows": rows_out,
        "reasons": reason_rows,
        "hist": hist_rows,
        "elapsed_s": time.perf_counter() - t0,
    }


def _aggregate_apnea_rows(
    rows: list[dict[str, Any]],
    key_fields: list[str],
    *,
    complete: bool = True,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda v: tuple(str(x) for x in v)):
        items = groups[key]
        counts = aggregate_counts_rows(items, complete=complete)
        base = dict(zip(key_fields, key))
        row = {
            **base,
            "n_records": len({it["record"] for it in items}),
            **flatten_counts_metrics(counts),
        }
        for field in (
            "loss_vs_no_rejection_removed",
            "loss_vs_no_rejection_correct",
            "loss_vs_no_rejection_wrong",
            "loss_vs_no_rejection_unknown",
            "loss_vs_legacy@0.65_removed",
            "loss_vs_legacy@0.65_correct",
            "loss_vs_legacy@0.65_wrong",
            "loss_vs_legacy@0.65_unknown",
            "loss_vs_v2_auto@0.75_removed",
            "loss_vs_v2_auto@0.75_correct",
            "loss_vs_v2_auto@0.75_wrong",
            "loss_vs_v2_auto@0.75_unknown",
        ):
            row[field] = int(sum(int(it.get(field, 0)) for it in items))
        out.append(row)
    return out


def run_apnea(
    config: dict[str, Any],
    out_dir: Path,
    *,
    data_dir: Path = DEFAULT_DATA / "apnea-ecg",
    tables_dir: Path = DEFAULT_TABLES,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [
        line.strip()
        for line in (data_dir / "RECORDS").read_text().splitlines()
        if line.strip() and not line.strip().endswith("r")
    ]
    if len(names) != 70:
        raise ValueError(f"ожидалось 70 записей Apnea-ECG, получено {len(names)}")
    grid = [float(v) for v in config["threshold_grid"]]
    jobs = [
        (name, config, str(data_dir), str(tables_dir), str(out_dir), grid)
        for name in names
    ]
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(apnea_process_record, jobs, chunksize=1):
                results.append(result)
    else:
        for job in jobs:
            results.append(apnea_process_record(job))
    rows: list[dict[str, Any]] = []
    reasons: list[dict[str, Any]] = []
    hist: list[dict[str, Any]] = []
    for result in results:
        rows.extend(result["rows"])
        reasons.extend(result["reasons"])
        hist.extend(result["hist"])
    rows.sort(key=lambda r: (r["record"], r["method"], r["mode"], r["threshold"]))
    write_csv(out_dir / "apnea_records.csv", rows)
    write_csv(out_dir / "apnea_reasons.csv", reasons)
    write_csv(out_dir / "apnea_score_hist.csv", hist)
    summary = _aggregate_apnea_rows(
        rows, ["method", "mode", "threshold", "version", "rejection_mode", "ppg_mode"]
    )
    write_csv(out_dir / "apnea_summary.csv", summary)
    # Контрольная таблица.
    control_rows: list[dict[str, Any]] = []
    control_check: dict[str, Any] = {}
    for (method, mode, threshold), (exp_cov, exp_wrong) in APNEA_CONTROL.items():
        row = next(
            r
            for r in summary
            if r["method"] == method
            and r["mode"] == mode
            and abs(float(r["threshold"]) - threshold) < 1e-9
        )
        actual_cov = float(row["coverage"])
        actual_wrong = float(row["wrong"])
        match_cov = abs(actual_cov - exp_cov) <= 0.0001
        match_wrong = abs(actual_wrong - exp_wrong) <= 0.0001
        key = f"{method}/{mode}/{threshold:.2f}"
        control_check[key] = {
            "expected_coverage": exp_cov,
            "actual_coverage": actual_cov,
            "expected_wrong": exp_wrong,
            "actual_wrong": actual_wrong,
            "coverage_match": match_cov,
            "wrong_match": match_wrong,
            "reference": int(row["count_reference"]),
            "issued": int(row["count_issued"]),
            "matched": int(row["count_matched"]),
            "bad": int(row["count_bad"]),
        }
        control_rows.append(
            {
                "method": method,
                "mode": mode,
                "threshold": threshold,
                "expected_coverage": exp_cov,
                "actual_coverage": actual_cov,
                "expected_wrong": exp_wrong,
                "actual_wrong": actual_wrong,
                "coverage_match": match_cov,
                "wrong_match": match_wrong,
                "reference": int(row["count_reference"]),
                "issued": int(row["count_issued"]),
                "matched": int(row["count_matched"]),
                "bad": int(row["count_bad"]),
            }
        )
    write_csv(out_dir / "apnea_control_table.csv", control_rows)
    denominator_ok = all(
        int(r["count_reference"]) == APNEA_REFERENCE
        for r in summary
        if r["mode"] != "no_rejection"
    )
    control_check["denominator"] = {
        "expected": APNEA_REFERENCE,
        "actual": sorted({int(r["count_reference"]) for r in summary}),
        "match": denominator_ok,
    }
    write_json(out_dir / "apnea_control_check.json", control_check)
    # Статистика по записям: нулевые, <10%, медиана, худшие.
    record_stats: list[dict[str, Any]] = []
    worst_rows: list[dict[str, Any]] = []
    for method in ("xqrs", "neurokit"):
        for mode in MODES:
            for threshold in [0.0] if mode == "no_rejection" else grid:
                subset = [
                    r
                    for r in rows
                    if r["method"] == method
                    and r["mode"] == mode
                    and abs(float(r["threshold"]) - threshold) < 1e-9
                ]
                if not subset:
                    continue
                covs = np.array([float(r["coverage"]) for r in subset])
                zero = sum(1 for r in subset if int(r["count_issued"]) == 0)
                below10 = int((covs < 0.10).sum())
                worst = sorted(subset, key=lambda r: float(r["coverage"]))[:5]
                record_stats.append(
                    {
                        "method": method,
                        "mode": mode,
                        "threshold": threshold,
                        "n_records": len(subset),
                        "zero_accepted_records": zero,
                        "coverage_below_10pct_records": below10,
                        "median_coverage": float(np.median(covs)),
                        "min_coverage": float(covs.min()),
                        "max_coverage": float(covs.max()),
                        "worst_record": worst[0]["record"],
                        "worst_coverage": float(worst[0]["coverage"]),
                    }
                )
                for rank, r in enumerate(worst, start=1):
                    worst_rows.append(
                        {
                            "method": method,
                            "mode": mode,
                            "threshold": threshold,
                            "rank": rank,
                            "record": r["record"],
                            "coverage": r["coverage"],
                            "wrong": r["wrong"],
                            "issued": r["count_issued"],
                            "matched": r["count_matched"],
                            "review_share": r["review_share"],
                            "reject_share": r["reject_share"],
                        }
                    )
    write_csv(out_dir / "apnea_record_stats.csv", record_stats)
    write_csv(out_dir / "apnea_worst_records.csv", worst_rows)
    selected_rows = [
        r
        for r in rows
        if r["record"] in SELECTED_RECORDS
        and r["mode"] in ("legacy", "v2_auto", "v2_ecg", "v2_ppg")
        and abs(float(r["threshold"]) - 0.65) < 1e-9
    ]
    write_csv(out_dir / "apnea_selected_records.csv", selected_rows)
    # Известные регрессионные случаи Apnea отдельно.
    regression_rows = [r for r in rows if r["record"] in REGRESSION_APNEA]
    write_csv(out_dir / "apnea_regression_examples.csv", regression_rows)
    # Прямой пересчёт исторического пониженного порога v2_auto против
    # v2_ecg на выбранных записях (без PPG они должны совпадать).
    direct_rows: list[dict[str, Any]] = []
    for record in SELECTED_RECORDS:
        for method in ("xqrs", "neurokit"):
            for threshold in (0.60, 0.65):
                auto = next(
                    (
                        r
                        for r in rows
                        if r["record"] == record
                        and r["method"] == method
                        and r["mode"] == "v2_auto"
                        and abs(float(r["threshold"]) - threshold) < 1e-9
                    ),
                    None,
                )
                ecg = next(
                    (
                        r
                        for r in rows
                        if r["record"] == record
                        and r["method"] == method
                        and r["mode"] == "v2_ecg"
                        and abs(float(r["threshold"]) - threshold) < 1e-9
                    ),
                    None,
                )
                if auto is None or ecg is None:
                    continue
                direct_rows.append(
                    {
                        "record": record,
                        "method": method,
                        "threshold": threshold,
                        "auto_issued": int(auto["count_issued"]),
                        "ecg_issued": int(ecg["count_issued"]),
                        "auto_review": int(auto["count_review"]),
                        "ecg_review": int(ecg["count_review"]),
                        "auto_reject": int(auto["count_reject"]),
                        "ecg_reject": int(ecg["count_reject"]),
                        "auto_matched": int(auto["count_matched"]),
                        "ecg_matched": int(ecg["count_matched"]),
                        "auto_bad": int(auto["count_bad"]),
                        "ecg_bad": int(ecg["count_bad"]),
                        "issued_diff": int(auto["count_issued"])
                        - int(ecg["count_issued"]),
                        "review_diff": int(auto["count_review"])
                        - int(ecg["count_review"]),
                        "reject_diff": int(auto["count_reject"])
                        - int(ecg["count_reject"]),
                        "matched_diff": int(auto["count_matched"])
                        - int(ecg["count_matched"]),
                        "bad_diff": int(auto["count_bad"]) - int(ecg["count_bad"]),
                    }
                )
    write_csv(out_dir / "apnea_direct_check.csv", direct_rows)
    # Leave-one-out по записям и отдельно для связанной пары c05/c06.
    loo_rows: list[dict[str, Any]] = []
    for method in ("xqrs", "neurokit"):
        for mode in MODES:
            thresholds = [0.0] if mode == "no_rejection" else grid
            for threshold in thresholds:
                group_rows = [
                    r
                    for r in rows
                    if r["method"] == method
                    and r["mode"] == mode
                    and abs(float(r["threshold"]) - threshold) < 1e-9
                ]
                if not group_rows:
                    continue
                total = aggregate_counts_rows(group_rows, complete=True)
                total_metrics = metrics_from_counts(total)
                loo_rows.append(
                    {
                        "method": method,
                        "mode": mode,
                        "threshold": threshold,
                        "excluded": "none",
                        "n_records": len(group_rows),
                        "coverage": total_metrics["coverage"]["value"],
                        "wrong": total_metrics["wrong"]["value"],
                        "issued": int(total["issued"]),
                        "matched": int(total["matched"]),
                        "bad": int(total["bad"]),
                        "reference": int(total["reference"]),
                        "review": int(total["review"]),
                        "reject": int(total["reject"]),
                        "proposed": int(total["proposed"]),
                    }
                )
                for row in group_rows:
                    counts = {
                        key: int(total[key]) - int(row[f"count_{key}"])
                        for key in (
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
                        )
                    }
                    counts["absolute_ms"] = float(total["absolute_ms"]) - float(
                        row["count_absolute_ms"]
                    )
                    counts["complete"] = True
                    metrics = metrics_from_counts(counts)
                    loo_rows.append(
                        {
                            "method": method,
                            "mode": mode,
                            "threshold": threshold,
                            "excluded": row["record"],
                            "n_records": len(group_rows) - 1,
                            "coverage": metrics["coverage"]["value"],
                            "wrong": metrics["wrong"]["value"],
                            "issued": int(counts["issued"]),
                            "matched": int(counts["matched"]),
                            "bad": int(counts["bad"]),
                            "reference": int(counts["reference"]),
                            "review": int(counts["review"]),
                            "reject": int(counts["reject"]),
                            "proposed": int(counts["proposed"]),
                        }
                    )
                pair = [r for r in group_rows if r["record"] in ("c05", "c06")]
                if len(pair) == 2:
                    counts = {
                        key: int(total[key]) - sum(int(r[f"count_{key}"]) for r in pair)
                        for key in (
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
                        )
                    }
                    counts["absolute_ms"] = float(total["absolute_ms"]) - sum(
                        float(r["count_absolute_ms"]) for r in pair
                    )
                    counts["complete"] = True
                    metrics = metrics_from_counts(counts)
                    loo_rows.append(
                        {
                            "method": method,
                            "mode": mode,
                            "threshold": threshold,
                            "excluded": "c05+c06",
                            "n_records": len(group_rows) - 2,
                            "coverage": metrics["coverage"]["value"],
                            "wrong": metrics["wrong"]["value"],
                            "issued": int(counts["issued"]),
                            "matched": int(counts["matched"]),
                            "bad": int(counts["bad"]),
                            "reference": int(counts["reference"]),
                            "review": int(counts["review"]),
                            "reject": int(counts["reject"]),
                            "proposed": int(counts["proposed"]),
                        }
                    )
    write_csv(out_dir / "apnea_leave_one_out.csv", loo_rows)
    # Разбор x02.
    x02_summary: dict[str, Any] = {}
    for method in ("xqrs", "neurokit"):
        detail_path = out_dir / f"x02_detail_{method}.csv"
        if not detail_path.exists():
            continue
        with detail_path.open(newline="") as stream:
            detail = list(csv.DictReader(stream))
        decisions = Counter(row["decision_v2_auto_075"] for row in detail)
        reasons = Counter()
        for row in detail:
            if row["decision_v2_auto_075"] == "accept":
                continue
            row_reasons = [r for r in row["reasons"].split("|") if r]
            if not row_reasons and row["decision_v2_auto_075"] == "review":
                row_reasons = ["borderline_score"]
            for reason in row_reasons:
                reasons[reason] += 1
        binding = Counter(row["binding_component"] for row in detail)
        scores = np.array(
            [float(row["score"]) for row in detail if row["score"] not in ("", "None")]
        )
        legacy_scores = np.array(
            [
                float(row["legacy_score"])
                for row in detail
                if row["legacy_score"] not in ("", "None")
            ]
        )
        legacy_accept = [
            row for row in detail if row["decision_legacy_065"] == "accept"
        ]
        legacy_accept_decisions = Counter(
            row["decision_v2_auto_075"] for row in legacy_accept
        )
        legacy_accept_reasons = Counter()
        for row in legacy_accept:
            if row["decision_v2_auto_075"] == "accept":
                continue
            row_reasons = [r for r in row["reasons"].split("|") if r]
            if not row_reasons and row["decision_v2_auto_075"] == "review":
                row_reasons = ["borderline_score"]
            for reason in row_reasons:
                legacy_accept_reasons[reason] += 1
        legacy_accept_binding = Counter(
            row["binding_component"] for row in legacy_accept
        )
        legacy_accept_scores = np.array(
            [
                float(row["score"])
                for row in legacy_accept
                if row["score"] not in ("", "None")
            ]
        )
        x02_summary[method] = {
            "n_intervals": len(detail),
            "decisions_v2_auto_075": dict(decisions),
            "reasons_non_accept_v2_auto_075": dict(reasons.most_common()),
            "binding_component": dict(binding.most_common()),
            "legacy_accept_to_v2_auto_075": {
                "n_legacy_accept": len(legacy_accept),
                "decisions": dict(legacy_accept_decisions),
                "reasons_non_accept": dict(legacy_accept_reasons.most_common()),
                "binding_component": dict(legacy_accept_binding.most_common()),
                "score_quantiles": {
                    "min": float(legacy_accept_scores.min())
                    if len(legacy_accept_scores)
                    else None,
                    "median": float(np.median(legacy_accept_scores))
                    if len(legacy_accept_scores)
                    else None,
                    "p90": float(np.percentile(legacy_accept_scores, 90))
                    if len(legacy_accept_scores)
                    else None,
                    "max": float(legacy_accept_scores.max())
                    if len(legacy_accept_scores)
                    else None,
                },
            },
            "score_quantiles": {
                "min": float(scores.min()) if len(scores) else None,
                "p10": float(np.percentile(scores, 10)) if len(scores) else None,
                "median": float(np.median(scores)) if len(scores) else None,
                "p90": float(np.percentile(scores, 90)) if len(scores) else None,
                "max": float(scores.max()) if len(scores) else None,
                "ge_075": int((scores >= 0.75).sum()) if len(scores) else 0,
                "ge_065": int((scores >= 0.65).sum()) if len(scores) else 0,
            },
            "legacy_score_quantiles": {
                "median": float(np.median(legacy_scores))
                if len(legacy_scores)
                else None,
                "p90": float(np.percentile(legacy_scores, 90))
                if len(legacy_scores)
                else None,
                "max": float(legacy_scores.max()) if len(legacy_scores) else None,
            },
            "decisions_legacy_065": dict(
                Counter(row["decision_legacy_065"] for row in detail)
            ),
            "decisions_v2_auto_065": dict(
                Counter(row["decision_v2_auto_065"] for row in detail)
            ),
            "decisions_v2_ecg_065": dict(
                Counter(row["decision_v2_ecg_065"] for row in detail)
            ),
            "decisions_v2_ppg_065": dict(
                Counter(row["decision_v2_ppg_065"] for row in detail)
            ),
        }
    write_json(out_dir / "apnea_x02_summary.json", x02_summary)
    _plot_apnea(out_dir, summary)
    elapsed = time.perf_counter() - t0
    return {
        "records": len(names),
        "rows": len(rows),
        "elapsed_s": elapsed,
        "control_check": control_check,
        "x02": x02_summary,
    }


def _plot_apnea(out_dir: Path, summary: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, method in zip(axes, ("neurokit", "xqrs")):
        for mode in ("legacy", "v2_auto", "v2_ecg", "v2_ppg"):
            subset = sorted(
                [r for r in summary if r["method"] == method and r["mode"] == mode],
                key=lambda r: float(r["threshold"]),
            )
            if not subset:
                continue
            cov = [100 * float(r["coverage"]) for r in subset]
            wrong = [100 * float(r["wrong"]) for r in subset]
            ax.plot(cov, wrong, "o-", label=mode)
        ax.set_title(method)
        ax.set_xlabel("Покрытие RR, %")
        ax.set_ylabel("wrong среди выданных, %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Apnea-ECG: ошибка от покрытия (машинные метки N)")
    fig.tight_layout()
    fig.savefig(out_dir / "apnea_error_vs_coverage.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------


def _synthetic_cases(
    config: dict[str, Any], split: str, seed: int
) -> list[dict[str, Any]]:
    synthetic = _load_script("evaluate_synthetic.py")
    config_split = dict(config)
    config_split["seed"] = seed
    cases: list[dict[str, Any]] = []
    for fs in config["rates"]:
        wave_id = f"{split}_{fs}_variable"
        for name, case in synthetic.peak_cases(fs, seed=seed).items():
            cases.append(
                {
                    "split": split,
                    "wave_id": wave_id,
                    "case_type": "peak_corruption",
                    "kind": "peak",
                    "variant": name,
                    "level": 0.0,
                    "target": "none",
                    "method": "proposals",
                    "detect_method": None,
                    "fs": fs,
                    "x": case["x"],
                    "truth": case["truth"],
                    "proposals": case["proposals"],
                    "start": None,
                    "stop": None,
                }
            )
        for case in synthetic.waveform_cases(fs, config_split, seed=seed):
            cases.append(
                {
                    "split": split,
                    "wave_id": wave_id,
                    "case_type": "waveform_known_peaks",
                    "kind": case["kind"],
                    "variant": case["variant"],
                    "level": float(case["level"]),
                    "target": case["target"],
                    "method": "proposals",
                    "detect_method": None,
                    "fs": fs,
                    "x": case["y"],
                    "truth": case["truth"],
                    "proposals": case["truth"],
                    "start": case["start"],
                    "stop": case["stop"],
                }
            )
            for method in ("xqrs", "neurokit"):
                cases.append(
                    {
                        "split": split,
                        "wave_id": wave_id,
                        "case_type": "detector_full",
                        "kind": case["kind"],
                        "variant": case["variant"],
                        "level": float(case["level"]),
                        "target": case["target"],
                        "method": method,
                        "detect_method": method,
                        "fs": fs,
                        "x": case["y"],
                        "truth": case["truth"],
                        "proposals": None,
                        "start": case["start"],
                        "stop": case["stop"],
                    }
                )
        # Разные ритмы, полярность и пауза.
        rhythm_waves: list[tuple[str, np.ndarray, np.ndarray]] = []
        for bpm in (50, 75, 110):
            x, truth = make_regular_ecg(fs, 30, bpm, seed=seed)
            rhythm_waves.append((f"regular_{bpm}bpm", x, truth))
        xp, tp = synthetic.make_pause_ecg(fs, seed=seed)
        rhythm_waves.append(("pause_1600ms", xp, tp))
        xpol, tpol = synthetic.make_polarity_ecg(fs, seed=seed)
        rhythm_waves.append(("polarity_variation", xpol, tpol))
        for name, x, truth in rhythm_waves:
            wave_id = f"{split}_{fs}_{name}"
            for variant, proposals in (
                ("clean", truth),
                ("deleted_peak", np.delete(truth, min(10, len(truth) - 2))),
            ):
                cases.append(
                    {
                        "split": split,
                        "wave_id": wave_id,
                        "case_type": "peak_corruption",
                        "kind": "rhythm",
                        "variant": f"{name}_{variant}",
                        "level": 0.0,
                        "target": "none",
                        "method": "proposals",
                        "detect_method": None,
                        "fs": fs,
                        "x": x,
                        "truth": truth,
                        "proposals": proposals,
                        "start": None,
                        "stop": None,
                    }
                )
            cases.append(
                {
                    "split": split,
                    "wave_id": wave_id,
                    "case_type": "waveform_known_peaks",
                    "kind": "rhythm",
                    "variant": name,
                    "level": 0.0,
                    "target": "ecg",
                    "method": "proposals",
                    "detect_method": None,
                    "fs": fs,
                    "x": x,
                    "truth": truth,
                    "proposals": truth,
                    "start": None,
                    "stop": None,
                }
            )
            for method in ("xqrs", "neurokit"):
                cases.append(
                    {
                        "split": split,
                        "wave_id": wave_id,
                        "case_type": "detector_full",
                        "kind": "rhythm",
                        "variant": name,
                        "level": 0.0,
                        "target": "ecg",
                        "method": method,
                        "detect_method": method,
                        "fs": fs,
                        "x": x,
                        "truth": truth,
                        "proposals": None,
                        "start": None,
                        "stop": None,
                    }
                )
    return cases


def synthetic_process_case(job: tuple[Any, ...]) -> dict[str, Any]:
    case, config, grid = job
    fs = int(case["fs"])
    x = np.asarray(case["x"], dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    truth = np.asarray(case["truth"], dtype=int)
    proposals = case["proposals"]
    other_peaks = None
    if proposals is None:
        try:
            method = str(case["detect_method"])
            other_method = {"xqrs": "neurokit", "neurokit": "xqrs"}[method]
            proposals = detect(x[:, 0], fs, method)
            other_peaks = detect(x[:, 0], fs, other_method)
        except Exception as exc:  # pragma: no cover - защита от сбоя детектора
            return {
                "error": {
                    "split": case["split"],
                    "wave_id": case["wave_id"],
                    "case_type": case["case_type"],
                    "kind": case["kind"],
                    "variant": case["variant"],
                    "level": case["level"],
                    "target": case["target"],
                    "method": case["method"],
                    "fs": fs,
                    "error": str(exc),
                },
                "rows": [],
            }
    proposals = np.asarray(proposals, dtype=int)
    ix, rr = intervals(proposals, x[:, 0], fs)
    params = rejection_params(config)
    base_threshold = float(params.get("accept_threshold", 0.75))
    tolerance_ms = float(config["tolerance_ms"])
    core, _ = _assess_core(
        x,
        proposals,
        fs,
        config,
        other_peaks=other_peaks,
        breaks=None,
        ppg_ok=False,
        ppg_requested=False,
    )
    by_end = {int(item.end): item for item in core}
    legacy_sc, _ = assess(x, proposals, fs, False)
    reasons_ix: list[tuple[str, ...]] = []
    scores_ix: list[float | None] = []
    legacy_ix: list[float | None] = []
    for i in ix:
        end = int(proposals[i + 1])
        item = by_end.get(end)
        # У legacy есть собственный балл (включая 0 при недостатке ударов).
        # Отсутствие оценки формы в новой версии не меняет контрольный режим.
        legacy_ix.append(float(min(legacy_sc[i], legacy_sc[i + 1])))
        if item is not None:
            reasons_ix.append(tuple(item.reasons))
            scores_ix.append(item.score)
        else:
            reasons_ix.append(("insufficient_context",))
            scores_ix.append(None)
    stages: dict[str, dict[str, np.ndarray]] = {}
    stage_meta: dict[str, tuple[str, float]] = {}
    sk = stage_key("no_rejection", 0.0)
    stages[sk] = masks_from_labels(np.full(len(ix), "accept", dtype=object))
    stage_meta[sk] = ("no_rejection", 0.0)
    for t in grid:
        labels = labels_for_mode_threshold("legacy", reasons_ix, legacy_ix, params, t)
        sk = stage_key("legacy", t)
        stages[sk] = masks_from_labels(labels)
        stage_meta[sk] = ("legacy", t)
    base_auto = labels_for_mode_threshold(
        "v2_auto", reasons_ix, scores_ix, params, base_threshold
    )
    for mode in ("v2_ecg", "v2_ppg", "v2_auto"):
        for t in grid:
            labels = labels_for_mode_threshold(
                mode,
                reasons_ix,
                scores_ix,
                params,
                t,
                base_labels=base_auto if mode == "v2_auto" else None,
                ppg_requested=(mode == "v2_ppg"),
            )
            sk = stage_key(mode, t)
            stages[sk] = masks_from_labels(labels)
            stage_meta[sk] = (mode, t)
    baseline_keeps = {
        "no_rejection": np.ones(len(ix), dtype=bool),
        "legacy@0.65": stages[stage_key("legacy", 0.65)]["keep"],
        "v2_auto@0.75": stages[stage_key("v2_auto", 0.75)]["keep"],
    }
    breaks = max(0, len(proposals) - 1) - len(ix)
    result = evaluate_stages_with_losses(
        truth,
        proposals,
        fs,
        ix,
        rr,
        stages,
        complete=True,
        tolerance_ms=tolerance_ms,
        breaks=breaks,
        baseline_keeps=baseline_keeps,
    )
    start = case.get("start")
    stop = case.get("stop")
    corrupted = np.zeros(len(ix), dtype=bool)
    if start is not None and stop is not None:
        for k, i in enumerate(ix):
            a, b = int(proposals[i]), int(proposals[i + 1])
            corrupted[k] = a < int(stop) and b > int(start)
    rows: list[dict[str, Any]] = []
    for sk, (mode, t) in stage_meta.items():
        st = result["stages"][sk]
        counts = st["counts"]
        keep = stages[sk]["keep"]
        review = stages[sk]["review"]
        reject = stages[sk]["reject"]
        row: dict[str, Any] = {
            "split": case["split"],
            "wave_id": case["wave_id"],
            "case_type": case["case_type"],
            "kind": case["kind"],
            "variant": case["variant"],
            "level": case["level"],
            "target": case["target"],
            "method": case["method"],
            "fs": fs,
            "mode": mode,
            "threshold": t,
            **_mode_meta(mode, config, case["method"]),
            "n_peaks": int(len(proposals)),
            "n_proposed": int(len(ix)),
            "breaks": int(breaks),
            "reference": int(counts["reference"]),
            "corrupted_intervals": int(corrupted.sum()),
            "accepted_corrupted": int((keep & corrupted).sum()),
            "review_corrupted": int((review & corrupted).sum()),
            "reject_corrupted": int((reject & corrupted).sum()),
            "accepted_clean": int((keep & ~corrupted).sum()),
            "review_clean": int((review & ~corrupted).sum()),
            "reject_clean": int((reject & ~corrupted).sum()),
        }
        row.update(flatten_counts_metrics(counts))
        for base_name, loss in st["losses"].items():
            for cls in ("removed", "correct", "wrong", "unknown"):
                row[f"loss_vs_{base_name}_{cls}"] = int(loss[cls])
        rows.append(row)
    return {"error": None, "rows": rows}


def _aggregate_synthetic_rows(
    rows: list[dict[str, Any]],
    key_fields: list[str],
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda v: tuple(str(x) for x in v)):
        items = groups[key]
        counts = aggregate_counts_rows(items, complete=True)
        base = dict(zip(key_fields, key))
        row = {
            **base,
            "n_cases": len(items),
            "n_waves": len({it["wave_id"] for it in items}),
            "accepted_corrupted": int(
                sum(int(it["accepted_corrupted"]) for it in items)
            ),
            "corrupted_intervals": int(
                sum(int(it["corrupted_intervals"]) for it in items)
            ),
            **flatten_counts_metrics(counts),
        }
        for field in (
            "loss_vs_no_rejection_removed",
            "loss_vs_no_rejection_correct",
            "loss_vs_no_rejection_wrong",
            "loss_vs_no_rejection_unknown",
            "loss_vs_legacy@0.65_removed",
            "loss_vs_legacy@0.65_correct",
            "loss_vs_legacy@0.65_wrong",
            "loss_vs_legacy@0.65_unknown",
            "loss_vs_v2_auto@0.75_removed",
            "loss_vs_v2_auto@0.75_correct",
            "loss_vs_v2_auto@0.75_wrong",
            "loss_vs_v2_auto@0.75_unknown",
        ):
            row[field] = int(sum(int(it.get(field, 0)) for it in items))
        out.append(row)
    return out


def _synthetic_grid(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Сетка для выбора порога по протоколу.

    Основная метрика — фактические ошибки RR среди выданных интервалов:
    ``errors = bad + unmatched_accepted`` (``wrong_num_peak``) на размеченных
    случаях с известной истиной. Пересечение с маской помехи
    (``accepted_corrupted_wave``) — только диагностика участков, а не ошибка
    RR, и в ``errors`` не входит.

    Для ``proposals`` (порча списка пиков + известные пики на испорченной
    волне) ошибки считаются по обоим типам случаев; на волне с известными
    пиками ``bad`` и ``unmatched_accepted`` равны нулю, поэтому вклад даёт
    только порча списка пиков. Для полного прохода детектором
    (``xqrs``/``neurokit``) эталон известен полностью, ошибки считаются по
    ``detector_full``.
    """
    out: list[dict[str, Any]] = []
    for method in ("proposals", "xqrs", "neurokit"):
        representation = "proposals" if method == "proposals" else "detector_full"
        for mode in MODES:
            thresholds = (
                [0.0]
                if mode == "no_rejection"
                else sorted({float(r["threshold"]) for r in rows})
            )
            for threshold in thresholds:
                if method == "proposals":
                    peak_rows = [
                        r
                        for r in rows
                        if r["split"] == split
                        and r["method"] == method
                        and r["case_type"] == "peak_corruption"
                        and r["mode"] == mode
                        and abs(float(r["threshold"]) - threshold) < 1e-9
                    ]
                    wave_rows = [
                        r
                        for r in rows
                        if r["split"] == split
                        and r["method"] == method
                        and r["case_type"] == "waveform_known_peaks"
                        and r["mode"] == mode
                        and abs(float(r["threshold"]) - threshold) < 1e-9
                    ]
                    combined_rows = peak_rows + wave_rows
                    diagnostic_rows = wave_rows
                    grid_source = "peak_corruption+waveform_known_peaks"
                else:
                    peak_rows = [
                        r
                        for r in rows
                        if r["split"] == split
                        and r["method"] == method
                        and r["case_type"] == "detector_full"
                        and r["mode"] == mode
                        and abs(float(r["threshold"]) - threshold) < 1e-9
                    ]
                    wave_rows = []
                    combined_rows = peak_rows
                    diagnostic_rows = peak_rows
                    grid_source = "detector_full"
                if not combined_rows:
                    continue
                peak_counts = aggregate_counts_rows(peak_rows, complete=True)
                wave_counts = aggregate_counts_rows(wave_rows, complete=True)
                combined = aggregate_counts_rows(combined_rows, complete=True)
                wrong_num_peak = int(
                    peak_counts["bad"] + peak_counts["unmatched_accepted"]
                )
                rr_errors = int(combined["bad"] + combined["unmatched_accepted"])
                accepted_corrupted = int(
                    sum(int(r["accepted_corrupted"]) for r in diagnostic_rows)
                )
                errors = rr_errors
                metrics = metrics_from_counts(combined)
                out.append(
                    {
                        "split": split,
                        "method": method,
                        "representation": representation,
                        "grid_source": grid_source,
                        "mode": mode,
                        "threshold": threshold,
                        **_mode_meta(mode, {}, method),
                        "errors": errors,
                        "rr_errors": rr_errors,
                        "wrong_num_peak": wrong_num_peak,
                        "accepted_corrupted_wave": accepted_corrupted,
                        "coverage": metrics["coverage"]["value"],
                        "wrong": metrics["wrong"]["value"],
                        "mae": metrics["mae"]["value"],
                        "over50": metrics["over50"]["value"],
                        "review_share": metrics["review_share"]["value"],
                        "reject_share": metrics["reject_share"]["value"],
                        "n_peak_cases": len(peak_rows),
                        "n_wave_cases": len(wave_rows),
                        "peak_counts": peak_counts,
                        "wave_counts": wave_counts,
                        "combined_counts": combined,
                    }
                )
    return out


def run_synthetic(
    config: dict[str, Any],
    out_dir: Path,
    *,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = [float(v) for v in config["threshold_grid"]]
    split_cfg = config["protocol"]["split"]["synthetic"]
    splits = {
        "dev": int(split_cfg["dev_seed"]),
        "test": int(split_cfg["test_seed"]),
    }
    jobs: list[tuple[Any, ...]] = []
    for split, seed in splits.items():
        for case in _synthetic_cases(config, split, seed):
            jobs.append((case, config, grid))
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(synthetic_process_case, jobs, chunksize=4):
                results.append(result)
    else:
        for job in jobs:
            results.append(synthetic_process_case(job))
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for result in results:
        rows.extend(result["rows"])
        if result["error"] is not None:
            errors.append(result["error"])
    rows.sort(
        key=lambda r: (
            r["split"],
            r["wave_id"],
            r["case_type"],
            r["kind"],
            r["variant"],
            r["method"],
            r["mode"],
            r["threshold"],
        )
    )
    write_csv(out_dir / "synthetic_cases.csv", rows)
    if errors:
        write_csv(out_dir / "synthetic_errors.csv", errors)
        raise RuntimeError(
            f"Сбой детектора в {len(errors)} сценариях. Подбор порога остановлен."
        )
    summary = _aggregate_synthetic_rows(
        rows,
        [
            "split",
            "case_type",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "synthetic_summary.csv", summary)
    by_kind = _aggregate_synthetic_rows(
        rows,
        [
            "split",
            "case_type",
            "kind",
            "method",
            "mode",
            "threshold",
        ],
    )
    write_csv(out_dir / "synthetic_by_kind.csv", by_kind)
    dev_grid = _synthetic_grid(rows, "dev")
    test_grid = _synthetic_grid(rows, "test")
    write_csv(out_dir / "synthetic_dev_grid.csv", dev_grid)
    write_csv(out_dir / "synthetic_test_grid.csv", test_grid)
    _plot_synthetic(out_dir, summary)
    return {
        "cases": len(jobs),
        "rows": len(rows),
        "errors": len(errors),
        "elapsed_s": time.perf_counter() - t0,
    }


def _plot_synthetic(out_dir: Path, summary: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, case_type, method in zip(
        axes,
        ("peak_corruption", "detector_full"),
        ("proposals", "neurokit"),
    ):
        for mode in ("legacy", "v2_auto", "v2_ecg", "v2_ppg"):
            subset = sorted(
                [
                    r
                    for r in summary
                    if r["split"] == "dev"
                    and r["case_type"] == case_type
                    and r["method"] == method
                    and r["mode"] == mode
                ],
                key=lambda r: float(r["threshold"]),
            )
            if not subset:
                continue
            cov = [100 * float(r["coverage"]) for r in subset]
            wrong = [100 * float(r["wrong"]) for r in subset]
            ax.plot(cov, wrong, "o-", label=mode)
        ax.set_title(f"{case_type} ({method})")
        ax.set_xlabel("Покрытие RR, %")
        ax.set_ylabel("wrong среди выданных, %")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle("Синтетика (dev): ошибка от покрытия")
    fig.tight_layout()
    fig.savefig(out_dir / "synthetic_error_vs_coverage.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# MIMIC short windows
# ---------------------------------------------------------------------------

MIMIC_MAIN_THRESHOLD = 0.65
MIMIC_MAIN_MODES = ("no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto")
REGRESSION_SEGMENTS = ("3346682_0003", "3034224_0060")
REGRESSION_APNEA = ("x30",)


def _ppg_changes(ecg: np.ndarray, ppg: np.ndarray, available: list[bool]) -> int:
    """Сколько решений изменилось при включении PPG на том же пороге."""
    changed = ecg != ppg
    if np.any(changed & ~np.asarray(available, dtype=bool)):
        raise ValueError("Без локальной PPG решение должно совпадать с ЭКГ")
    return int(np.count_nonzero(changed))


def _mimic_accumulate(
    acc: dict[tuple[Any, ...], dict[str, Any]],
    key: tuple[Any, ...],
    counts: dict[str, Any],
    losses: dict[str, dict[str, int]],
    accepted_classes: dict[str, int],
    *,
    window_id: str,
    ppg_available_intervals: int,
    ppg_influenced_intervals: int,
    ppg_interval_count: int,
    ppg_ok: bool,
) -> None:
    entry = acc.get(key)
    if entry is None:
        entry = {
            "counts": {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "proposed": 0,
                "issued": 0,
                "matched": 0,
                "reference": 0,
                "absolute_ms": 0.0,
                "bad": 0,
                "unmatched_accepted": 0,
                "review": 0,
                "reject": 0,
                "breaks": 0,
            },
            "losses": {},
            "accepted": {"correct": 0, "wrong": 0, "unknown": 0},
            "ppg_available_intervals": 0,
            "ppg_influenced_intervals": 0,
            "ppg_interval_count": 0,
            "n_scenarios": 0,
            "ppg_ok_scenarios": 0,
            "window_ids": set(),
        }
        acc[key] = entry
    for name in entry["counts"]:
        value = counts.get(name, 0)
        entry["counts"][name] += float(value) if name == "absolute_ms" else int(value)
    for base_name, loss in losses.items():
        target = entry["losses"].setdefault(
            base_name,
            {"removed": 0, "correct": 0, "wrong": 0, "unknown": 0},
        )
        for cls in ("removed", "correct", "wrong", "unknown"):
            target[cls] += int(loss.get(cls, 0))
    for cls in ("correct", "wrong", "unknown"):
        entry["accepted"][cls] += int(accepted_classes.get(cls, 0))
    entry["ppg_available_intervals"] += int(ppg_available_intervals)
    entry["ppg_influenced_intervals"] += int(ppg_influenced_intervals)
    entry["ppg_interval_count"] += int(ppg_interval_count)
    entry["n_scenarios"] += 1
    entry["ppg_ok_scenarios"] += int(ppg_ok)
    entry["window_ids"].add(window_id)


def _mimic_aggregate_rows(
    acc: dict[tuple[Any, ...], dict[str, Any]],
    key_fields: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in sorted(acc, key=lambda v: tuple(str(x) for x in v)):
        entry = acc[key]
        counts = dict(entry["counts"])
        counts["complete"] = False
        base = dict(zip(key_fields, key))
        row: dict[str, Any] = {
            **base,
            "n_windows": len(entry["window_ids"]),
            "n_scenarios": int(entry["n_scenarios"]),
            "ppg_ok_scenarios": int(entry["ppg_ok_scenarios"]),
            "ppg_available_intervals": int(entry["ppg_available_intervals"]),
            "ppg_influenced_intervals": int(entry["ppg_influenced_intervals"]),
            "ppg_interval_count": int(entry["ppg_interval_count"]),
            **flatten_counts_metrics(counts),
        }
        for base_name, loss in entry["losses"].items():
            for cls in ("removed", "correct", "wrong", "unknown"):
                row[f"loss_vs_{base_name}_{cls}"] = int(loss[cls])
        for cls in ("correct", "wrong", "unknown"):
            row[f"accepted_own_clean_{cls}"] = int(entry["accepted"][cls])
        rows.append(row)
    return rows


def mimic_process_record(job: tuple[Any, ...]) -> dict[str, Any]:
    record, windows, config, segments_path, out_dir, grid = job
    t0 = time.perf_counter()
    segments: dict[str, dict[str, str]] = {}
    with Path(segments_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            segments[row["segment"]] = row
    params = rejection_params(config)
    base_threshold = float(params.get("accept_threshold", 0.75))
    tolerance_ms = float(config["tolerance_ms"])
    acc: dict[tuple[Any, ...], dict[str, Any]] = {}
    identity_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []
    win_path = Path(out_dir) / "parts" / f"win_{record}.csv.gz"
    win_fields: list[str] | None = None
    win_stream = gzip.open(win_path, "wt", newline="", compresslevel=2)
    win_writer: csv.DictWriter | None = None
    checks = {
        "ppg_vs_clean_checks": 0,
        "ppg_vs_clean_ecg_equal": 0,
        "ppg_vs_clean_peaks_equal": 0,
        "ppg_vs_clean_v2_ecg_equal": 0,
        "both_vs_ecg_checks": 0,
        "both_vs_ecg_ecg_equal": 0,
        "both_vs_ecg_peaks_equal": 0,
        "both_vs_ecg_v2_ecg_equal": 0,
        "ppg_fallback_checks": 0,
        "ppg_fallback_equal": 0,
    }
    try:
        for meta in windows:
            seg = segments[meta["segment"]]
            local_start = int(meta["start"]) - int(meta["segment_offset"])
            local_stop = int(meta["stop"]) - int(meta["segment_offset"])
            fs = int(meta["fs"])
            x = read(Path(seg["path"]), local_start, local_stop, ["II", "PLETH"])
            key = f"{meta['segment']}_{meta['start']}"
            items = list(variants_v2(x, fs, key, config))
            wid = f"{meta['record']}_{meta['segment']}_{meta['start']}"
            clean_peaks: dict[str, np.ndarray] = {}
            control_ecg_labels: dict[str, dict[float, np.ndarray]] = {}
            ecg_cache: dict[
                tuple[str, float, str],
                tuple[
                    np.ndarray,
                    dict[str, np.ndarray],
                    dict[str, dict[float, np.ndarray]],
                ],
            ] = {}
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
                    peaks = {
                        method: detect(y[:, 0], fs, method)
                        for method in ("xqrs", "neurokit")
                    }
                    clean_peaks = {
                        method: peaks[method].copy() for method in ("xqrs", "neurokit")
                    }
                elif target == "ppg":
                    peaks = {
                        method: clean_peaks[method].copy()
                        for method in ("xqrs", "neurokit")
                    }
                elif target == "ecg":
                    peaks = {
                        method: detect(y[:, 0], fs, method)
                        for method in ("xqrs", "neurokit")
                    }
                elif target == "both":
                    cache_key = (kind, level, variant)
                    if cache_key in ecg_cache:
                        _, ref_peaks, _ = ecg_cache[cache_key]
                        peaks = {
                            method: ref_peaks[method].copy()
                            for method in ("xqrs", "neurokit")
                        }
                    else:
                        peaks = {
                            method: detect(y[:, 0], fs, method)
                            for method in ("xqrs", "neurokit")
                        }
                else:
                    peaks = {
                        method: detect(y[:, 0], fs, method)
                        for method in ("xqrs", "neurokit")
                    }
                labels_ecg_by_method: dict[str, dict[float, np.ndarray]] = {}
                labels_ppg_by_method: dict[str, dict[float, np.ndarray]] = {}
                ppg_info_by_method: dict[str, dict[str, Any]] = {}
                for method in ("xqrs", "neurokit"):
                    pred = peaks[method]
                    other = peaks["neurokit" if method == "xqrs" else "xqrs"]
                    ix, rr = intervals(pred, y[:, 0], fs)
                    n_intervals = int(len(ix))
                    legacy_sc, _ = assess(y, pred, fs, False)
                    legacy_score = (
                        np.minimum(legacy_sc[ix], legacy_sc[ix + 1])
                        if n_intervals
                        else np.array([], dtype=float)
                    )
                    core_ecg, _ = _assess_core(
                        y,
                        pred,
                        fs,
                        config,
                        other_peaks=other,
                        breaks=None,
                        ppg_ok=False,
                        ppg_requested=False,
                    )
                    by_end_ecg = {int(item.end): item for item in core_ecg}
                    if ppg_ok:
                        core_ppg, _ = _assess_core(
                            y,
                            pred,
                            fs,
                            config,
                            other_peaks=other,
                            breaks=None,
                            ppg_ok=True,
                            ppg_requested=True,
                        )
                        by_end_ppg = {int(item.end): item for item in core_ppg}
                    else:
                        by_end_ppg = by_end_ecg
                    ppg_info = analyze_ppg(y, pred, fs, params, ppg_ok, requested=True)
                    ppg_info_by_method[method] = ppg_info
                    reasons_ecg: list[tuple[str, ...]] = []
                    scores_ecg: list[float | None] = []
                    reasons_ppg: list[tuple[str, ...]] = []
                    scores_ppg: list[float | None] = []
                    ppg_available_flags: list[bool] = []
                    for i in ix:
                        end = int(pred[i + 1])
                        item_ecg = by_end_ecg.get(end)
                        item_ppg = by_end_ppg.get(end)
                        if item_ecg is not None:
                            reasons_ecg.append(tuple(item_ecg.reasons))
                            scores_ecg.append(item_ecg.score)
                        else:
                            reasons_ecg.append(("insufficient_context",))
                            scores_ecg.append(None)
                        if item_ppg is not None:
                            reasons_ppg.append(tuple(item_ppg.reasons))
                            scores_ppg.append(item_ppg.score)
                            ppg_available_flags.append(
                                bool(item_ppg.ppg_available) if ppg_ok else False
                            )
                        else:
                            reasons_ppg.append(("insufficient_context",))
                            scores_ppg.append(None)
                            ppg_available_flags.append(False)
                    legacy_ix = [float(v) for v in legacy_score]
                    stages: dict[str, dict[str, np.ndarray]] = {}
                    stage_labels: dict[str, np.ndarray] = {}
                    stage_meta: dict[str, tuple[str, float]] = {}
                    sk = stage_key("no_rejection", 0.0)
                    labels = np.full(n_intervals, "accept", dtype=object)
                    stages[sk] = masks_from_labels(labels)
                    stage_labels[sk] = labels
                    stage_meta[sk] = ("no_rejection", 0.0)
                    for t in grid:
                        labels = labels_for_mode_threshold(
                            "legacy", reasons_ecg, legacy_ix, params, t
                        )
                        sk = stage_key("legacy", t)
                        stages[sk] = masks_from_labels(labels)
                        stage_labels[sk] = labels
                        stage_meta[sk] = ("legacy", t)
                    base_auto = labels_for_mode_threshold(
                        "v2_auto",
                        reasons_ppg if ppg_ok else reasons_ecg,
                        scores_ppg if ppg_ok else scores_ecg,
                        params,
                        base_threshold,
                        ppg_requested=ppg_ok,
                        ppg_available=ppg_ok,
                        ppg_influenced=ppg_ok,
                    )
                    for mode in ("v2_ecg", "v2_ppg", "v2_auto"):
                        for t in grid:
                            if mode == "v2_ecg":
                                labels = labels_for_mode_threshold(
                                    "v2_ecg",
                                    reasons_ecg,
                                    scores_ecg,
                                    params,
                                    t,
                                    ppg_requested=False,
                                    ppg_available=False,
                                    ppg_influenced=False,
                                )
                            elif mode == "v2_ppg":
                                labels = labels_for_mode_threshold(
                                    "v2_ppg",
                                    reasons_ppg,
                                    scores_ppg,
                                    params,
                                    t,
                                    ppg_requested=True,
                                    ppg_available=ppg_ok,
                                    ppg_influenced=ppg_ok,
                                )
                            else:
                                labels = labels_for_mode_threshold(
                                    "v2_auto",
                                    reasons_ppg if ppg_ok else reasons_ecg,
                                    scores_ppg if ppg_ok else scores_ecg,
                                    params,
                                    t,
                                    base_labels=base_auto,
                                    ppg_requested=ppg_ok,
                                    ppg_available=ppg_ok,
                                    ppg_influenced=ppg_ok,
                                )
                            sk = stage_key(mode, t)
                            stages[sk] = masks_from_labels(labels)
                            stage_labels[sk] = labels
                            stage_meta[sk] = (mode, t)
                    labels_ecg_by_method[method] = {
                        float(t): stage_labels[stage_key("v2_ecg", t)]
                        for t in (0.65, 0.75)
                    }
                    labels_ppg_by_method[method] = {
                        float(t): stage_labels[stage_key("v2_ppg", t)]
                        for t in (0.65, 0.75)
                    }
                    baseline_keeps = {
                        "no_rejection": np.ones(n_intervals, dtype=bool),
                        "legacy@0.65": stages[stage_key("legacy", 0.65)]["keep"],
                        "v2_auto@0.75": stages[stage_key("v2_auto", 0.75)]["keep"],
                        "v2_ecg@0.75": stages[stage_key("v2_ecg", 0.75)]["keep"],
                        "v2_ecg@0.65": stages[stage_key("v2_ecg", 0.65)]["keep"],
                    }
                    breaks = max(0, len(pred) - 1) - n_intervals
                    result = evaluate_many_stages(
                        clean_peaks[method],
                        pred,
                        fs,
                        ix,
                        rr,
                        stages,
                        complete=False,
                        tolerance_ms=tolerance_ms,
                        breaks=breaks,
                        baseline_keeps=baseline_keeps,
                    )
                    ppg_avail_count = int(sum(ppg_available_flags))
                    for sk, (mode, t) in stage_meta.items():
                        ppg_infl_count = (
                            _ppg_changes(
                                stage_labels[stage_key("v2_ecg", t)],
                                stage_labels[sk],
                                ppg_available_flags,
                            )
                            if mode in ("v2_ppg", "v2_auto")
                            else 0
                        )
                        st = result["stages"][sk]
                        counts = st["counts"]
                        losses = st["losses"]
                        accepted_classes = st["accepted_classes"]
                        key_fields = (
                            meta["split"],
                            meta["patient"],
                            meta["record"],
                            meta["category"],
                            kind,
                            variant,
                            target,
                            level,
                            method,
                            mode,
                            t,
                            _mode_meta(mode, config, method)["version"],
                            _mode_meta(mode, config, method)["rejection_mode"],
                            _mode_meta(mode, config, method)["ppg_mode"],
                        )
                        _mimic_accumulate(
                            acc,
                            key_fields,
                            counts,
                            losses,
                            accepted_classes,
                            window_id=wid,
                            ppg_available_intervals=(
                                ppg_avail_count if mode in ("v2_ppg", "v2_auto") else 0
                            ),
                            ppg_influenced_intervals=(
                                ppg_infl_count if mode in ("v2_ppg", "v2_auto") else 0
                            ),
                            ppg_interval_count=(
                                n_intervals
                                if (mode == "v2_ppg" or (mode == "v2_auto" and ppg_ok))
                                else 0
                            ),
                            ppg_ok=ppg_ok,
                        )
                        is_main = (mode == "no_rejection") or (
                            abs(t - MIMIC_MAIN_THRESHOLD) < 1e-9
                            and mode in MIMIC_MAIN_MODES
                        )
                        if is_main:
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
                                "mode": mode,
                                "threshold": t,
                                **_mode_meta(mode, config, method),
                                "in_overall_ecg": in_overall,
                                "ppg_ok": ppg_ok,
                                "ppg_global_available": bool(ppg_info["available"]),
                                "ppg_assigned_fraction": float(
                                    ppg_info["assigned_fraction"]
                                ),
                                "ppg_delay_consistency": float(
                                    ppg_info["delay_consistency"]
                                ),
                                "ppg_delay_mad_s": ppg_info["delay_mad_s"],
                                "ppg_sign": int(ppg_info["sign"]),
                                "ppg_reason": str(ppg_info["reason"]),
                                "ppg_requested": (
                                    True
                                    if mode == "v2_ppg"
                                    else (bool(ppg_ok) if mode == "v2_auto" else False)
                                ),
                                "ppg_available": (
                                    bool(ppg_info["available"])
                                    if mode in ("v2_ppg", "v2_auto")
                                    else False
                                ),
                                "ppg_influenced": (
                                    bool(ppg_infl_count)
                                    if mode in ("v2_ppg", "v2_auto")
                                    else False
                                ),
                                "ppg_available_intervals": (
                                    ppg_avail_count
                                    if mode in ("v2_ppg", "v2_auto")
                                    else 0
                                ),
                                "ppg_influenced_intervals": (
                                    ppg_infl_count
                                    if mode in ("v2_ppg", "v2_auto")
                                    else 0
                                ),
                                "ppg_interval_count": (
                                    n_intervals
                                    if (
                                        mode == "v2_ppg"
                                        or (mode == "v2_auto" and ppg_ok)
                                    )
                                    else 0
                                ),
                                "n_peaks": int(len(pred)),
                                "n_intervals": n_intervals,
                                "breaks": int(breaks),
                                "reference": int(counts["reference"]),
                            }
                            row.update(flatten_counts_metrics(counts))
                            for base_name, loss in losses.items():
                                for cls in ("removed", "correct", "wrong", "unknown"):
                                    row[f"loss_vs_{base_name}_{cls}"] = int(loss[cls])
                            for cls in ("correct", "wrong", "unknown"):
                                row[f"accepted_own_clean_{cls}"] = int(
                                    accepted_classes[cls]
                                )
                            if win_writer is None:
                                win_fields = list(row)
                                win_writer = csv.DictWriter(
                                    win_stream,
                                    fieldnames=win_fields,
                                    extrasaction="ignore",
                                )
                                win_writer.writeheader()
                            win_writer.writerow(row)
                            if meta["segment"] in REGRESSION_SEGMENTS:
                                reg_rows.append(row)
                # Проверки независимости и возврата к ЭКГ.
                if kind == "control":
                    control_ecg_labels = {
                        m: labels_ecg_by_method[m] for m in ("xqrs", "neurokit")
                    }
                if target == "ppg":
                    ecg_equal = bool(np.array_equal(y[:, 0], x[:, 0], equal_nan=True))
                    for method in ("xqrs", "neurokit"):
                        peaks_equal = bool(
                            np.array_equal(peaks[method], clean_peaks[method])
                        )
                        v2_ecg_equal = bool(
                            method in control_ecg_labels
                            and all(
                                np.array_equal(
                                    labels_ecg_by_method[method][t],
                                    control_ecg_labels[method][t],
                                )
                                for t in (0.65, 0.75)
                            )
                        )
                        checks["ppg_vs_clean_checks"] += 1
                        checks["ppg_vs_clean_ecg_equal"] += int(ecg_equal)
                        checks["ppg_vs_clean_peaks_equal"] += int(peaks_equal)
                        checks["ppg_vs_clean_v2_ecg_equal"] += int(v2_ecg_equal)
                        identity_rows.append(
                            {
                                "window_id": wid,
                                "category": "ppg_vs_clean",
                                "kind": kind,
                                "variant": variant,
                                "level": level,
                                "method": method,
                                "ecg_equal": ecg_equal,
                                "peaks_equal": peaks_equal,
                                "v2_ecg_equal": v2_ecg_equal,
                                "ppg_ok": ppg_ok,
                                "ppg_available": bool(
                                    ppg_info_by_method[method]["available"]
                                ),
                            }
                        )
                elif target == "ecg":
                    ecg_cache[(kind, level, variant)] = (
                        y[:, 0].copy(),
                        {m: peaks[m].copy() for m in ("xqrs", "neurokit")},
                        {
                            m: {
                                t: labels_ecg_by_method[m][t].copy()
                                for t in (0.65, 0.75)
                            }
                            for m in ("xqrs", "neurokit")
                        },
                    )
                elif target == "both":
                    cache_key = (kind, level, variant)
                    if cache_key in ecg_cache:
                        ref_ecg, ref_peaks, ref_labels = ecg_cache[cache_key]
                        ecg_equal = bool(
                            np.array_equal(y[:, 0], ref_ecg, equal_nan=True)
                        )
                        for method in ("xqrs", "neurokit"):
                            peaks_equal = bool(
                                np.array_equal(peaks[method], ref_peaks[method])
                            )
                            v2_ecg_equal = bool(
                                all(
                                    np.array_equal(
                                        labels_ecg_by_method[method][t],
                                        ref_labels[method][t],
                                    )
                                    for t in (0.65, 0.75)
                                )
                            )
                            checks["both_vs_ecg_checks"] += 1
                            checks["both_vs_ecg_ecg_equal"] += int(ecg_equal)
                            checks["both_vs_ecg_peaks_equal"] += int(peaks_equal)
                            checks["both_vs_ecg_v2_ecg_equal"] += int(v2_ecg_equal)
                            identity_rows.append(
                                {
                                    "window_id": wid,
                                    "category": "both_vs_ecg",
                                    "kind": kind,
                                    "variant": variant,
                                    "level": level,
                                    "method": method,
                                    "ecg_equal": ecg_equal,
                                    "peaks_equal": peaks_equal,
                                    "v2_ecg_equal": v2_ecg_equal,
                                    "ppg_ok": ppg_ok,
                                    "ppg_available": bool(
                                        ppg_info_by_method[method]["available"]
                                    ),
                                }
                            )
                for method in ("xqrs", "neurokit"):
                    if (not ppg_ok) or (
                        not bool(ppg_info_by_method[method]["available"])
                    ):
                        fallback_equal = bool(
                            all(
                                np.array_equal(
                                    labels_ppg_by_method[method][t],
                                    labels_ecg_by_method[method][t],
                                )
                                for t in (0.65, 0.75)
                            )
                        )
                        checks["ppg_fallback_checks"] += 1
                        checks["ppg_fallback_equal"] += int(fallback_equal)
    finally:
        win_stream.close()
    agg_rows = _mimic_aggregate_rows(
        acc,
        [
            "split",
            "patient",
            "record",
            "category",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(Path(out_dir) / "parts" / f"agg_{record}.csv", agg_rows)
    write_csv(Path(out_dir) / "parts" / f"identity_{record}.csv", identity_rows)
    if reg_rows:
        write_csv(Path(out_dir) / "parts" / f"reg_{record}.csv", reg_rows)
    return {
        "record": record,
        "n_windows": len(windows),
        "elapsed_s": time.perf_counter() - t0,
        "checks": checks,
    }


def _mimic_aggregate_from_parts(
    out_dir: Path,
    key_fields: list[str],
    *,
    exclude_ppg_only: bool = True,
) -> list[dict[str, Any]]:
    import pandas as pd

    parts = sorted((out_dir / "parts").glob("agg_*.csv"))
    if not parts:
        return []
    frames = [pd.read_csv(path) for path in parts]
    df = pd.concat(frames, ignore_index=True)
    if exclude_ppg_only and "target" in df.columns:
        df = df[df["target"] != "ppg"].copy()
    # Каждая пара запись/категория повторяется по вариантам и порогам.
    window_keys = ["record", "category"] if "category" in df.columns else ["record"]
    count_cols = [c for c in df.columns if c.startswith("count_")]
    loss_cols = [c for c in df.columns if c.startswith("loss_vs_")]
    accepted_cols = [c for c in df.columns if c.startswith("accepted_own_clean_")]
    sum_cols = (
        count_cols
        + loss_cols
        + accepted_cols
        + [
            "n_scenarios",
            "ppg_ok_scenarios",
            "ppg_available_intervals",
            "ppg_influenced_intervals",
            "ppg_interval_count",
        ]
    )
    grouped = df.groupby(key_fields, dropna=False, sort=True)
    rows: list[dict[str, Any]] = []
    for key, grp in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = dict(zip(key_fields, key))
        sums = {col: grp[col].sum() for col in sum_cols}
        n_windows = int(grp.drop_duplicates(window_keys)["n_windows"].sum())
        counts = {
            "tp": int(sums.get("count_tp", 0)),
            "fp": int(sums.get("count_fp", 0)),
            "fn": int(sums.get("count_fn", 0)),
            "proposed": int(sums.get("count_proposed", 0)),
            "issued": int(sums.get("count_issued", 0)),
            "matched": int(sums.get("count_matched", 0)),
            "reference": int(sums.get("count_reference", 0)),
            "absolute_ms": float(sums.get("count_absolute_ms", 0.0)),
            "bad": int(sums.get("count_bad", 0)),
            "unmatched_accepted": int(sums.get("count_unmatched_accepted", 0)),
            "review": int(sums.get("count_review", 0)),
            "reject": int(sums.get("count_reject", 0)),
            "breaks": int(sums.get("count_breaks", 0)),
            "complete": False,
        }
        row: dict[str, Any] = {
            **base,
            "n_windows": n_windows,
            "n_scenarios": int(sums["n_scenarios"]),
            "ppg_ok_scenarios": int(sums["ppg_ok_scenarios"]),
            "ppg_available_intervals": int(sums["ppg_available_intervals"]),
            "ppg_influenced_intervals": int(sums["ppg_influenced_intervals"]),
            "ppg_interval_count": int(sums["ppg_interval_count"]),
            **flatten_counts_metrics(counts),
        }
        for col in loss_cols + accepted_cols:
            row[col] = int(sums[col])
        rows.append(row)
    return rows


def run_mimic(
    config: dict[str, Any],
    out_dir: Path,
    *,
    windows_path: Path = DEFAULT_WINDOWS,
    segments_path: Path = DEFAULT_SEGMENTS,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = out_dir / "parts"
    if parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(parents=True)
    windows = list(csv.DictReader(windows_path.open(newline="")))
    if len(windows) != 447:
        raise ValueError(f"ожидалось 447 окон MIMIC, получено {len(windows)}")
    by_record: dict[str, list[dict[str, str]]] = {}
    for row in windows:
        by_record.setdefault(row["record"], []).append(row)
    record_names = sorted(by_record)
    grid = [float(v) for v in config["threshold_grid"]]
    jobs = [
        (record, rows, config, str(segments_path), str(out_dir), grid)
        for record, rows in sorted(by_record.items())
    ]
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(mimic_process_record, jobs, chunksize=1):
                results.append(result)
    else:
        for job in jobs:
            results.append(mimic_process_record(job))
    # Объединяем пооконные основные строки.
    combined = out_dir / "mimic_per_window.csv.gz"
    with gzip.open(combined, "wt", newline="", compresslevel=2) as out:
        writer: csv.DictWriter | None = None
        for record in record_names:
            part = parts / f"win_{record}.csv.gz"
            if not part.exists():
                continue
            with gzip.open(part, "rt", newline="") as stream:
                reader = csv.DictReader(stream)
                if writer is None:
                    writer = csv.DictWriter(
                        out, fieldnames=reader.fieldnames or [], extrasaction="ignore"
                    )
                    writer.writeheader()
                for item in reader:
                    writer.writerow(item)
    # Идентичность.
    identity_rows: list[dict[str, Any]] = []
    for record in record_names:
        part = parts / f"identity_{record}.csv"
        if part.exists():
            with part.open(newline="") as stream:
                identity_rows.extend(csv.DictReader(stream))
    write_csv(out_dir / "mimic_identity_check.csv", identity_rows)
    checks = (
        {
            key: int(sum(int(r["checks"][key]) for r in results))
            for key in results[0]["checks"]
        }
        if results
        else {}
    )
    # Агрегаты по всем порогам.
    base_keys = [
        "split",
        "patient",
        "record",
        "kind",
        "variant",
        "target",
        "level",
        "method",
        "mode",
        "threshold",
        "version",
        "rejection_mode",
        "ppg_mode",
    ]
    by_record = _mimic_aggregate_from_parts(out_dir, base_keys)
    write_csv(out_dir / "mimic_by_record.csv", by_record)
    by_patient = _mimic_aggregate_from_parts(
        out_dir,
        [
            "split",
            "patient",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "mimic_by_patient.csv", by_patient)
    by_split = _mimic_aggregate_from_parts(
        out_dir,
        [
            "split",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "mimic_by_split.csv", by_split)
    overall = _mimic_aggregate_from_parts(
        out_dir,
        [
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "mimic_overall.csv", overall)
    by_source = _mimic_aggregate_from_parts(
        out_dir,
        [
            "split",
            "category",
            "target",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
        exclude_ppg_only=False,
    )
    write_csv(out_dir / "mimic_by_source.csv", by_source)
    by_category = _mimic_aggregate_from_parts(
        out_dir,
        [
            "split",
            "kind",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
        ],
        exclude_ppg_only=False,
    )
    write_csv(out_dir / "mimic_by_split_kind_target_level.csv", by_category)
    # Все цели, включая PPG-only, для сравнения PPG вкл/выкл на одних входах.
    by_target = _mimic_aggregate_from_parts(
        out_dir,
        [
            "split",
            "kind",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
        exclude_ppg_only=False,
    )
    write_csv(out_dir / "mimic_by_target.csv", by_target)
    # Известные регрессионные случаи MIMIC отдельно.
    reg_rows: list[dict[str, Any]] = []
    for record in record_names:
        part = parts / f"reg_{record}.csv"
        if part.exists():
            with part.open(newline="") as stream:
                reg_rows.extend(csv.DictReader(stream))
    write_csv(out_dir / "mimic_regression_examples.csv", reg_rows)
    _plot_mimic(out_dir, overall)
    return {
        "windows": len(windows),
        "records": len(record_names),
        "elapsed_s": time.perf_counter() - t0,
        "checks": checks,
    }


def _plot_mimic(out_dir: Path, overall: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, method in zip(axes, ("neurokit", "xqrs")):
        for mode in ("legacy", "v2_auto", "v2_ecg", "v2_ppg"):
            subset = sorted(
                [r for r in overall if r["method"] == method and r["mode"] == mode],
                key=lambda r: float(r["threshold"]),
            )
            if not subset:
                continue
            cov = [100 * float(r["coverage"]) for r in subset]
            mae = [float(r["mae"]) for r in subset]
            ax.plot(cov, mae, "o-", label=mode)
        ax.set_title(method)
        ax.set_xlabel("Покрытие own_clean, %")
        ax.set_ylabel("MAE, мс")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MIMIC: ошибка от покрытия (own_clean, не истинная точность)")
    fig.tight_layout()
    fig.savefig(out_dir / "mimic_error_vs_coverage.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# MIMIC long records
# ---------------------------------------------------------------------------


def _long_read_stream(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[int, float | None]]]:
    peaks: dict[str, list[int]] = {"xqrs": [], "neurokit": []}
    scores: dict[str, dict[int, float | None]] = {"xqrs": {}, "neurokit": {}}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row.get("method", "")
            if method not in peaks:
                continue
            sample = int(row["sample"])
            peaks[method].append(sample)
            raw = row.get("score", "")
            scores[method][sample] = (
                float(raw) if raw not in ("", "None", "nan") else None
            )
    arrays = {
        method: np.asarray(sorted(values), dtype=int)
        for method, values in peaks.items()
    }
    return arrays, scores


def long_process_segment(job: tuple[Any, ...]) -> dict[str, Any]:
    seg, config, batch_dir, grid, chunk_s, context_s = job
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
            "skipped": "no_stream",
            "rows": [],
            "changes": [],
            "elapsed_s": time.perf_counter() - t0,
        }
    peaks_abs, score_map = _long_read_stream(stream_path)
    if not any(len(peaks_abs[method]) for method in ("xqrs", "neurokit")):
        return {
            "segment": segment,
            "record": record,
            "patient": patient,
            "split": split,
            "fs": fs,
            "n": n,
            "skipped": "no_peaks",
            "rows": [],
            "changes": [],
            "elapsed_s": time.perf_counter() - t0,
        }
    params = rejection_params(config)
    base_threshold = float(params.get("accept_threshold", 0.75))
    chunk_n = max(1, int(chunk_s * fs))
    context_n = max(0, int(context_s * fs))
    counts: dict[tuple[str, str, float], Counter[str]] = {}
    ppg_counts: dict[tuple[str, str, float], Counter[str]] = {}
    changes: dict[tuple[str, float, str, str, str], int] = {}
    for method in ("xqrs", "neurokit"):
        for mode in MODES:
            thresholds = [0.0] if mode == "no_rejection" else grid
            for t in thresholds:
                counts[(method, mode, float(t))] = Counter()
                ppg_counts[(method, mode, float(t))] = Counter()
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
        for method in ("xqrs", "neurokit"):
            local = peaks_abs[method] - offset
            mask = (local >= read_start) & (local < read_stop)
            peaks_rel[method] = local[mask] - read_start
        for method in ("xqrs", "neurokit"):
            pred = peaks_rel[method]
            if len(pred) < 2:
                continue
            other = peaks_rel["neurokit" if method == "xqrs" else "xqrs"]
            core_ecg, _ = _assess_core(
                x,
                pred,
                fs,
                config,
                other_peaks=other if len(other) else None,
                breaks=None,
                ppg_ok=False,
                ppg_requested=False,
            )
            by_end_ecg = {int(item.end): item for item in core_ecg}
            if ppg_ok:
                core_ppg, _ = _assess_core(
                    x,
                    pred,
                    fs,
                    config,
                    other_peaks=other if len(other) else None,
                    breaks=None,
                    ppg_ok=True,
                    ppg_requested=True,
                )
                by_end_ppg = {int(item.end): item for item in core_ppg}
            else:
                by_end_ppg = by_end_ecg
            ends = [
                int(item.end)
                for item in core_ecg
                if chunk_start_rel <= int(item.end) < chunk_end_rel
            ]
            if not ends:
                continue
            reasons_ecg: list[tuple[str, ...]] = []
            scores_ecg: list[float | None] = []
            reasons_ppg: list[tuple[str, ...]] = []
            scores_ppg: list[float | None] = []
            legacy_scores: list[float | None] = []
            ppg_available_flags: list[bool] = []
            for end in ends:
                item_ecg = by_end_ecg.get(end)
                item_ppg = by_end_ppg.get(end)
                reasons_ecg.append(
                    tuple(item_ecg.reasons) if item_ecg else ("insufficient_context",)
                )
                scores_ecg.append(item_ecg.score if item_ecg else None)
                reasons_ppg.append(
                    tuple(item_ppg.reasons) if item_ppg else ("insufficient_context",)
                )
                scores_ppg.append(item_ppg.score if item_ppg else None)
                ppg_available_flags.append(
                    bool(item_ppg.ppg_available) if ppg_ok and item_ppg else False
                )
                sample_abs = offset + read_start + end
                legacy_scores.append(score_map[method].get(sample_abs))
            n_int = len(ends)
            base_auto = labels_for_mode_threshold(
                "v2_auto",
                reasons_ppg if ppg_ok else reasons_ecg,
                scores_ppg if ppg_ok else scores_ecg,
                params,
                base_threshold,
                ppg_requested=ppg_ok,
                ppg_available=ppg_ok,
                ppg_influenced=ppg_ok,
            )
            labels_by_stage: dict[tuple[str, float], np.ndarray] = {}
            labels_by_stage[("no_rejection", 0.0)] = np.full(
                n_int, "accept", dtype=object
            )
            for t in grid:
                labels_by_stage[("legacy", float(t))] = labels_for_mode_threshold(
                    "legacy", reasons_ecg, legacy_scores, params, t
                )
            for mode in ("v2_ecg", "v2_ppg", "v2_auto"):
                for t in grid:
                    if mode == "v2_ecg":
                        labels = labels_for_mode_threshold(
                            "v2_ecg", reasons_ecg, scores_ecg, params, t
                        )
                    elif mode == "v2_ppg":
                        labels = labels_for_mode_threshold(
                            "v2_ppg",
                            reasons_ppg,
                            scores_ppg,
                            params,
                            t,
                            ppg_requested=True,
                            ppg_available=ppg_ok,
                            ppg_influenced=ppg_ok,
                        )
                    else:
                        labels = labels_for_mode_threshold(
                            "v2_auto",
                            reasons_ppg if ppg_ok else reasons_ecg,
                            scores_ppg if ppg_ok else scores_ecg,
                            params,
                            t,
                            base_labels=base_auto,
                            ppg_requested=ppg_ok,
                            ppg_available=ppg_ok,
                            ppg_influenced=ppg_ok,
                        )
                    labels_by_stage[(mode, float(t))] = labels
            for (mode, t), labels in labels_by_stage.items():
                counter = counts[(method, mode, t)]
                for label in labels:
                    counter[str(label)] += 1
                counter["proposed"] += n_int
                if mode in ("v2_ppg", "v2_auto"):
                    ppg_counts[(method, mode, t)]["ppg_available_intervals"] += int(
                        sum(ppg_available_flags)
                    )
                    ppg_counts[(method, mode, t)]["ppg_influenced_intervals"] += (
                        _ppg_changes(
                            labels_by_stage[("v2_ecg", t)], labels, ppg_available_flags
                        )
                    )
                    if mode == "v2_ppg" or (mode == "v2_auto" and ppg_ok):
                        ppg_counts[(method, mode, t)]["ppg_interval_count"] += n_int
            # Изменения v2_ecg -> v2_ppg на 0.65 и 0.75.
            for t in (0.65, 0.75):
                ecg_labels = labels_by_stage[("v2_ecg", float(t))]
                ppg_labels = labels_by_stage[("v2_ppg", float(t))]
                for k in range(n_int):
                    a = str(ecg_labels[k])
                    b = str(ppg_labels[k])
                    if a == b:
                        continue
                    transition = f"{a}->{b}"
                    change_type = (
                        "restrict"
                        if a == "accept" and b != "accept"
                        else (
                            "permit" if a != "accept" and b == "accept" else "relabel"
                        )
                    )
                    key = (method, float(t), transition, change_type, "")
                    changes[key] = changes.get(key, 0) + 1
                    for reason in reasons_ppg[k]:
                        rkey = (method, float(t), transition, change_type, reason)
                        changes[rkey] = changes.get(rkey, 0) + 1
    rows: list[dict[str, Any]] = []
    for (method, mode, t), counter in sorted(counts.items()):
        proposed = int(counter["proposed"])
        accept = int(counter["accept"])
        review = int(counter["review"])
        reject = int(counter["reject"])
        ppg_counter = ppg_counts[(method, mode, t)]
        rows.append(
            {
                "patient": patient,
                "record": record,
                "split": split,
                "segment": segment,
                "fs": fs,
                "method": method,
                "mode": mode,
                "threshold": t,
                **_mode_meta(mode, config, method),
                "proposed": proposed,
                "accept": accept,
                "review": review,
                "reject": reject,
                "accept_share": accept / proposed if proposed else None,
                "review_share": review / proposed if proposed else None,
                "reject_share": reject / proposed if proposed else None,
                "ppg_available_intervals": int(ppg_counter["ppg_available_intervals"]),
                "ppg_influenced_intervals": int(
                    ppg_counter["ppg_influenced_intervals"]
                ),
                "ppg_interval_count": int(ppg_counter["ppg_interval_count"]),
            }
        )
    change_rows = [
        {
            "patient": patient,
            "record": record,
            "split": split,
            "segment": segment,
            "method": method,
            "threshold": t,
            "transition": transition,
            "change_type": change_type,
            "reason": reason,
            "count": count,
        }
        for (method, t, transition, change_type, reason), count in sorted(
            changes.items()
        )
    ]
    return {
        "segment": segment,
        "record": record,
        "patient": patient,
        "split": split,
        "fs": fs,
        "n": n,
        "skipped": "",
        "rows": rows,
        "changes": change_rows,
        "elapsed_s": time.perf_counter() - t0,
    }


def _aggregate_long_rows(
    rows: list[dict[str, Any]], key_fields: list[str]
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda v: tuple(str(x) for x in v)):
        items = groups[key]
        base = dict(zip(key_fields, key))
        proposed = int(sum(int(it["proposed"]) for it in items))
        accept = int(sum(int(it["accept"]) for it in items))
        review = int(sum(int(it["review"]) for it in items))
        reject = int(sum(int(it["reject"]) for it in items))
        out.append(
            {
                **base,
                "n_segments": len({it["segment"] for it in items}),
                "n_records": len({it["record"] for it in items}),
                "proposed": proposed,
                "accept": accept,
                "review": review,
                "reject": reject,
                "accept_share": accept / proposed if proposed else None,
                "review_share": review / proposed if proposed else None,
                "reject_share": reject / proposed if proposed else None,
                "ppg_available_intervals": int(
                    sum(int(it["ppg_available_intervals"]) for it in items)
                ),
                "ppg_influenced_intervals": int(
                    sum(int(it["ppg_influenced_intervals"]) for it in items)
                ),
                "ppg_interval_count": int(
                    sum(int(it["ppg_interval_count"]) for it in items)
                ),
            }
        )
    return out


def run_long(
    config: dict[str, Any],
    out_dir: Path,
    *,
    segments_path: Path = DEFAULT_SEGMENTS,
    records_path: Path = DEFAULT_RECORDS,
    batch_dir: Path = DEFAULT_BATCH,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = list(csv.DictReader(records_path.open(newline="")))
    eligible = {r["record"] for r in records if r["eligible"] == "True"}
    segments = [
        s
        for s in csv.DictReader(segments_path.open(newline=""))
        if s["record"] in eligible and s["status"] in ("ok", "partial")
    ]
    segments.sort(key=lambda s: int(s["n"]), reverse=True)
    grid = [float(v) for v in config["threshold_grid"]]
    jobs = [(s, config, str(batch_dir), grid, 600, 5) for s in segments]
    results: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(long_process_segment, jobs, chunksize=1):
                results.append(result)
    else:
        for job in jobs:
            results.append(long_process_segment(job))
    rows: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    for result in results:
        rows.extend(result["rows"])
        changes.extend(result["changes"])
        if result["skipped"]:
            skipped_rows.append(
                {
                    "segment": result["segment"],
                    "record": result["record"],
                    "patient": result["patient"],
                    "split": result["split"],
                    "fs": result["fs"],
                    "n": result["n"],
                    "reason": result["skipped"],
                }
            )
    skipped_rows.sort(key=lambda r: (r["record"], r["segment"]))
    write_csv(out_dir / "long_summary.csv", rows)
    write_csv(out_dir / "long_changes.csv", changes)
    write_csv(out_dir / "long_skipped.csv", skipped_rows)
    skipped_by_reason: dict[str, int] = {}
    for row in skipped_rows:
        skipped_by_reason[row["reason"]] = skipped_by_reason.get(row["reason"], 0) + 1
    change_groups: dict[tuple[Any, ...], int] = {}
    for row in changes:
        key = (
            row["method"],
            row["threshold"],
            row["transition"],
            row["change_type"],
            row["reason"],
        )
        change_groups[key] = change_groups.get(key, 0) + int(row["count"])
    change_summary = [
        {
            "method": key[0],
            "threshold": key[1],
            "transition": key[2],
            "change_type": key[3],
            "reason": key[4],
            "count": count,
        }
        for key, count in sorted(change_groups.items())
    ]
    write_csv(out_dir / "long_changes_summary.csv", change_summary)
    overall = _aggregate_long_rows(
        rows, ["method", "mode", "threshold", "version", "rejection_mode", "ppg_mode"]
    )
    write_csv(out_dir / "long_aggregate_overall.csv", overall)
    by_split = _aggregate_long_rows(
        rows,
        [
            "split",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "long_aggregate_by_split.csv", by_split)
    by_patient = _aggregate_long_rows(
        rows,
        [
            "split",
            "patient",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "long_aggregate_by_patient.csv", by_patient)
    by_record = _aggregate_long_rows(
        rows,
        [
            "split",
            "patient",
            "record",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    write_csv(out_dir / "long_aggregate_by_record.csv", by_record)
    _plot_long(out_dir, overall)
    return {
        "segments": len(segments),
        "processed": sum(1 for r in results if not r["skipped"]),
        "skipped": sum(1 for r in results if r["skipped"]),
        "skipped_by_reason": skipped_by_reason,
        "rows": len(rows),
        "changes": len(changes),
        "elapsed_s": time.perf_counter() - t0,
    }


def _plot_long(out_dir: Path, overall: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, method in zip(axes, ("neurokit", "xqrs")):
        for mode in ("legacy", "v2_auto", "v2_ecg", "v2_ppg"):
            subset = sorted(
                [r for r in overall if r["method"] == method and r["mode"] == mode],
                key=lambda r: float(r["threshold"]),
            )
            if not subset:
                continue
            thresholds = [float(r["threshold"]) for r in subset]
            accept = [100 * float(r["accept_share"]) for r in subset]
            ax.plot(thresholds, accept, "o-", label=mode)
        ax.set_title(method)
        ax.set_xlabel("Порог")
        ax.set_ylabel("Доля accept, %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Длинные записи MIMIC: доля accept от порога (истины нет)")
    fig.tight_layout()
    fig.savefig(out_dir / "long_accept_vs_threshold.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def _select_threshold(
    grid_rows: list[dict[str, Any]],
    min_coverage: float,
    tie_break: list[str],
    mode_order: list[str],
    *,
    representation: str = "proposals",
) -> dict[str, Any] | None:
    if representation == "proposals":
        candidates = [
            row
            for row in grid_rows
            if row.get("method") == "proposals"
            and row.get("coverage") is not None
            and float(row["coverage"]) >= float(min_coverage)
        ]
    elif representation == "detector_full":
        candidates = [
            row
            for row in grid_rows
            if row.get("method") in ("xqrs", "neurokit")
            and row.get("coverage") is not None
            and float(row["coverage"]) >= float(min_coverage)
        ]
    else:
        raise ValueError(f"Неизвестное представление: {representation}")
    if not candidates:
        return None
    mode_rank = {mode: idx for idx, mode in enumerate(mode_order)}

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        key: list[Any] = []
        for item in tie_break:
            if item == "errors_asc":
                key.append(int(row["errors"]))
            elif item == "coverage_desc":
                key.append(-float(row["coverage"]))
            elif item == "threshold_asc":
                key.append(float(row["threshold"]))
            elif item == "mode_order":
                key.append(mode_rank.get(str(row["mode"]), 999))
            else:
                raise ValueError(f"Неизвестное правило tie_break: {item}")
        return tuple(key)

    return sorted(candidates, key=sort_key)[0]


def _clean_grid_row(row: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "split",
        "method",
        "representation",
        "grid_source",
        "mode",
        "threshold",
        "errors",
        "rr_errors",
        "wrong_num_peak",
        "accepted_corrupted_wave",
        "coverage",
        "wrong",
        "mae",
        "over50",
        "review_share",
        "reject_share",
        "n_peak_cases",
        "n_wave_cases",
    )
    return {field: row.get(field) for field in fields}


def _execution_config(
    config: dict[str, Any], selected: dict[str, Any]
) -> dict[str, Any]:
    """Один выбранный режим. Второй детектор нужен для признаков разногласия."""
    mode = str(selected["mode"])
    threshold = float(selected["threshold"])
    if selected["method"] not in config["detectors"]:
        raise ValueError("Для запуска нужен результат полного прохода детектора")
    execution = {
        **config,
        "primary_detector": selected["method"],
        "rejection_mode": mode,
        "ppg_mode": mode_ppg_mode(mode),
    }
    if mode.startswith("v2"):
        execution["rejection_v2"] = {
            **config["rejection_v2"],
            "accept_threshold": threshold,
        }
    elif mode == "legacy":
        execution["threshold"] = threshold
    return validate_config(execution)


def run_threshold(
    config: dict[str, Any],
    run_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    protocol_path: Path = DEFAULT_PROTOCOL,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    synthetic_dir = run_dir / "synthetic"
    if (synthetic_dir / "synthetic_errors.csv").exists():
        raise ValueError("Нельзя выбирать порог после сбоя детектора")
    dev_path = synthetic_dir / "synthetic_dev_grid.csv"
    test_path = synthetic_dir / "synthetic_test_grid.csv"
    if not dev_path.exists():
        raise FileNotFoundError(f"Нет {dev_path}; сначала выполните этап synthetic")
    with dev_path.open(newline="") as stream:
        dev_rows = list(csv.DictReader(stream))
    with test_path.open(newline="") as stream:
        test_rows = list(csv.DictReader(stream))
    for row in dev_rows + test_rows:
        for field in (
            "errors",
            "rr_errors",
            "wrong_num_peak",
            "accepted_corrupted_wave",
            "n_peak_cases",
            "n_wave_cases",
        ):
            if field in row and row[field] not in ("", "None", "nan"):
                row[field] = int(float(row[field]))
        for field in (
            "threshold",
            "coverage",
            "wrong",
            "mae",
            "over50",
            "review_share",
            "reject_share",
        ):
            row[field] = (
                None if row.get(field) in ("", "None", "nan") else float(row[field])
            )
    protocol = config["protocol"]
    variants = [float(v) for v in protocol["min_coverage_variants"]]
    tie_break = list(protocol["tie_break"])
    mode_order = ["no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto"]
    representations = list(
        protocol.get("representations", ["proposals", "detector_full"])
    )
    primary = str(protocol.get("selection_representation", "detector_full"))
    if primary not in representations:
        raise ValueError(
            f"Основное представление {primary} не в списке {representations}"
        )
    criterion = (
        "errors = bad + unmatched_accepted (фактические ошибки RR среди выданных); "
        "accepted_corrupted_wave — диагностика пересечения с маской помехи, "
        "в errors не входит"
    )
    selection_rows: list[dict[str, Any]] = []
    selection_json: dict[str, Any] = {
        "protocol": protocol,
        "tie_break": tie_break,
        "mode_order": mode_order,
        "selection_method": primary,
        "representations": representations,
        "criterion": criterion,
        "variants": {},
        "dev_grid": [_clean_grid_row(row) for row in dev_rows],
        "test_grid": [_clean_grid_row(row) for row in test_rows],
    }
    for min_cov in variants:
        variant: dict[str, Any] = {
            "min_coverage": min_cov,
            "selected": None,
            "test": None,
            "criterion_met": False,
            "by_representation": {},
        }
        for representation in representations:
            selected = _select_threshold(
                dev_rows,
                min_cov,
                tie_break,
                mode_order,
                representation=representation,
            )
            if selected is None:
                variant["by_representation"][representation] = {
                    "selected": None,
                    "test": None,
                    "criterion_met": False,
                }
                selection_rows.append(
                    {
                        "min_coverage": min_cov,
                        "representation": representation,
                        "selected": False,
                        "criterion_met": False,
                    }
                )
                continue
            test_match = next(
                (
                    r
                    for r in test_rows
                    if r["method"] == selected["method"]
                    and r["mode"] == selected["mode"]
                    and abs(float(r["threshold"]) - float(selected["threshold"])) < 1e-9
                ),
                None,
            )
            variant["by_representation"][representation] = {
                "selected": _clean_grid_row(selected),
                "test": _clean_grid_row(test_match) if test_match else None,
                "criterion_met": True,
            }
            selection_rows.append(
                {
                    "min_coverage": min_cov,
                    "representation": representation,
                    "selected": True,
                    "criterion_met": True,
                    "method": selected["method"],
                    "mode": selected["mode"],
                    "threshold": selected["threshold"],
                    "dev_errors": selected["errors"],
                    "dev_rr_errors": selected.get("rr_errors", selected["errors"]),
                    "dev_wrong_num_peak": selected["wrong_num_peak"],
                    "dev_accepted_corrupted_wave": selected["accepted_corrupted_wave"],
                    "dev_coverage": selected["coverage"],
                    "dev_wrong": selected["wrong"],
                    "dev_mae": selected["mae"],
                    "test_errors": test_match["errors"] if test_match else None,
                    "test_rr_errors": (
                        test_match.get("rr_errors", test_match["errors"])
                        if test_match
                        else None
                    ),
                    "test_wrong_num_peak": (
                        test_match["wrong_num_peak"] if test_match else None
                    ),
                    "test_accepted_corrupted_wave": (
                        test_match["accepted_corrupted_wave"] if test_match else None
                    ),
                    "test_coverage": test_match["coverage"] if test_match else None,
                    "test_wrong": test_match["wrong"] if test_match else None,
                    "test_mae": test_match["mae"] if test_match else None,
                }
            )
        primary_result = variant["by_representation"].get(primary, {})
        variant["selected"] = primary_result.get("selected")
        variant["test"] = primary_result.get("test")
        variant["criterion_met"] = bool(primary_result.get("criterion_met"))
        selection_json["variants"][str(min_cov)] = variant
    write_csv(run_dir / "threshold_selection.csv", selection_rows)
    write_json(run_dir / "threshold_selection.json", selection_json)
    default_min = float(protocol.get("min_coverage_default", variants[0]))
    default_variant = selection_json["variants"].get(str(default_min), {})
    default_selected = default_variant.get("selected")
    if not default_selected or not default_variant.get("test"):
        raise ValueError(
            "Для основного варианта нет выбора или контрольного результата"
        )
    execution = _execution_config(config, default_selected)
    execution_path = run_dir / "frozen_config.json"
    write_json(execution_path, execution)
    frozen = {
        "execution_config": execution_path.name,
        "execution_sha256": sha256_file(execution_path),
        "config": str(config_path.relative_to(ROOT))
        if config_path.is_relative_to(ROOT)
        else str(config_path),
        "config_sha256": sha256_file(config_path),
        "protocol": str(protocol_path.relative_to(ROOT))
        if protocol_path.is_relative_to(ROOT)
        else str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "min_coverage_default": default_min,
        "min_coverage_variants": variants,
        "tie_break": tie_break,
        "mode_order": mode_order,
        "selection_method": primary,
        "representations": representations,
        "criterion": criterion,
        "selected": default_selected,
        "selected_threshold": (
            default_selected.get("threshold") if default_selected else None
        ),
        "selected_mode": default_selected.get("mode") if default_selected else None,
        "selected_method": (
            default_selected.get("method") if default_selected else None
        ),
        "variants": selection_json["variants"],
        "rejection_mode": execution["rejection_mode"],
        "ppg_mode": execution["ppg_mode"],
        "threshold_grid": config.get("threshold_grid"),
        "detectors": config.get("detectors"),
        "seed": config.get("seed"),
        "tolerance_ms": config.get("tolerance_ms"),
        "context_s": config.get("context_s"),
        "seconds": config.get("seconds"),
        "rates": config.get("rates"),
        "levels": config.get("levels"),
        "sources": config.get("sources"),
        "rejection_v2": execution["rejection_v2"],
        "note": (
            "Порог и диапазон заморожены до просмотра ручных меток; "
            "выбор сделан на dev-синтетике по фактическим ошибкам RR "
            "(bad + unmatched_accepted), test показан отдельно. "
            "Пересечение с маской помехи (accepted_corrupted_wave) — "
            "диагностика, а не ошибка RR. Показаны оба представления: "
            "proposals и detector_full."
        ),
    }
    write_json(run_dir / "frozen_params.json", frozen)
    return {
        "variants": selection_rows,
        "selected_default": default_selected,
        "selection_method": primary,
        "representations": representations,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Manifest and CLI
# ---------------------------------------------------------------------------


def _input_checksums(config_path: Path, protocol_path: Path) -> dict[str, str]:
    paths = [
        config_path,
        protocol_path,
        ROOT / "configs/v2.json",
        ROOT / "docs/todo-audit.md",
        DEFAULT_WINDOWS,
        DEFAULT_SEGMENTS,
        DEFAULT_RECORDS,
        DEFAULT_TABLES / "batch_summary.csv",
        DEFAULT_V2 / "candidate/tables/batch_summary.csv",
        ROOT / "docs/results/checksums.sha256",
        DEFAULT_DATA / "apnea-ecg/RECORDS",
    ]
    out: dict[str, str] = {}
    for path in paths:
        if path.exists():
            try:
                key = str(path.relative_to(ROOT))
            except ValueError:
                key = os.path.relpath(path, ROOT)
            out[key] = sha256_file(path)
    return out


def _old_results_hash() -> str:
    return tree_hash(DEFAULT_OLD_RESULTS, root=ROOT)


def _relative_token(token: str) -> str:
    """Заменить абсолютный путь в аргументе команды на относительный от code."""
    root = str(ROOT)
    parent = str(ROOT.parent)
    if token == root:
        return "."
    if token == parent:
        return ".."
    if token.startswith(root + os.sep):
        return os.path.relpath(token, ROOT)
    if token.startswith(parent + os.sep):
        return os.path.relpath(token, ROOT)
    return token


def _relative_command(argv: list[str]) -> list[str]:
    """Команда для манифеста без абсолютных путей."""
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


def _write_manifest(
    run_dir: Path,
    *,
    run_id: str,
    config_path: Path,
    protocol_path: Path,
    config: dict[str, Any],
    stages: dict[str, Any],
    started_at: str,
    old_before: str,
    old_after: str | None,
    status: str,
    commands: list[list[str]],
    stage_timings: dict[str, Any],
    processing_modes: dict[str, str],
) -> None:
    if stage_timings:
        overall_started = min(
            str(item["started_at"]) for item in stage_timings.values()
        )
        overall_finished = max(
            str(item["finished_at"]) for item in stage_timings.values()
        )
    else:
        overall_started = started_at
        overall_finished = datetime.now(UTC).isoformat()
    unique_modes = sorted(set(processing_modes.values()))
    if not unique_modes:
        processing_mode = "serial"
    elif len(unique_modes) == 1:
        processing_mode = unique_modes[0]
    else:
        processing_mode = "mixed"
    frozen: dict[str, Any] = {}
    frozen_path = run_dir / "frozen_params.json"
    if frozen_path.exists():
        try:
            frozen = json.loads(frozen_path.read_text())
        except json.JSONDecodeError:
            frozen = {}
    manifest = {
        "run_id": run_id,
        "stage": "all" if len(stages) > 1 else next(iter(stages), None),
        "status": status,
        "started_at": overall_started,
        "finished_at": overall_finished,
        "command": commands[-1] if commands else [],
        "commands": commands,
        "stage_timings": stage_timings,
        "versions": collect_versions(),
        "git_head": git_head(ROOT),
        "config": str(config_path.relative_to(ROOT))
        if config_path.is_relative_to(ROOT)
        else str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_hash": config_hash(config),
        "protocol": str(protocol_path.relative_to(ROOT))
        if protocol_path.is_relative_to(ROOT)
        else str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "seed": config.get("seed"),
        "threshold_grid": config.get("threshold_grid"),
        "modes": list(MODES),
        "detectors": config.get("detectors"),
        "rejection_mode": config.get("rejection_mode"),
        "ppg_mode": config.get("ppg_mode"),
        "comparison_threshold": config.get("rejection_v2", {}).get("accept_threshold"),
        "threshold": frozen.get("selected_threshold"),
        "execution_config": frozen.get("execution_config"),
        "execution_sha256": frozen.get("execution_sha256"),
        "frozen_threshold": frozen.get("selected_threshold"),
        "frozen_mode": frozen.get("selected_mode"),
        "frozen_method": frozen.get("selected_method"),
        "frozen_selected": frozen.get("selected"),
        "frozen_params": "frozen_params.json" if frozen else None,
        "processing_mode": processing_mode,
        "processing_modes": processing_modes,
        "input_checksums": _input_checksums(config_path, protocol_path),
        "old_results_snapshot": {
            "before": old_before,
            "after": old_after,
            "unchanged": old_after == old_before if old_after is not None else None,
        },
        "stages": stages,
    }
    write_json(run_dir / "manifest.json", manifest)


def _prepare_run_dir(
    results_root: Path, run_id: str, *, force: bool, stage: str = "all"
) -> Path:
    if not run_id or run_id in (".", "..") or Path(run_id).name != run_id:
        raise SystemExit("Укажите простое имя прогона без пути")
    run_dir = results_root / run_id
    if run_dir.is_symlink() or any(
        run_dir.resolve().is_relative_to(path.resolve()) for path in DEFAULT_OLD_RESULTS
    ):
        raise SystemExit("Защищённый каталог результатов")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and not force:
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}
        done = manifest.get("stages", {})
        if (
            stage != "all"
            and done
            and stage not in done
            and not (run_dir / stage).exists()
        ):
            return run_dir
        if manifest.get("status") == "ok" or stage in done:
            raise SystemExit(
                f"Прогон {run_id} уже завершён ({manifest_path}). "
                "Выберите новый --run-id или укажите --force."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        choices=["apnea", "synthetic", "mimic", "long", "threshold", "all"],
        default=None,
    )
    parser.add_argument(
        "--stage",
        dest="stage_opt",
        choices=["apnea", "synthetic", "mimic", "long", "threshold", "all"],
        default=None,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--tables", default=str(DEFAULT_TABLES))
    parser.add_argument("--windows", default=str(DEFAULT_WINDOWS))
    parser.add_argument("--segments", default=str(DEFAULT_SEGMENTS))
    parser.add_argument("--records", default=str(DEFAULT_RECORDS))
    parser.add_argument("--batch", default=str(DEFAULT_BATCH))
    args = parser.parse_args()
    stage_arg = args.stage_opt or args.stage or "all"
    config_path = Path(args.config)
    protocol_path = Path(args.protocol)
    config = load_config(config_path)
    run_dir = _prepare_run_dir(
        Path(args.results_root), args.run_id, force=args.force, stage=stage_arg
    )
    started_at = datetime.now(UTC).isoformat()
    old_before = _old_results_hash()
    stages: dict[str, Any] = {}
    stage_timings: dict[str, Any] = {}
    processing_modes: dict[str, str] = {}
    commands: list[list[str]] = []
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text())
            if (
                previous.get("config_sha256") != sha256_file(config_path)
                or previous.get("protocol_sha256") != sha256_file(protocol_path)
                or previous.get("input_checksums")
                != _input_checksums(config_path, protocol_path)
            ):
                raise SystemExit(
                    "Входы или протокол изменились. Укажите новый --run-id."
                )
            if isinstance(previous.get("stages"), dict):
                stages = previous["stages"]
            if isinstance(previous.get("stage_timings"), dict):
                stage_timings = previous["stage_timings"]
            if isinstance(previous.get("processing_modes"), dict):
                processing_modes = previous["processing_modes"]
            if isinstance(previous.get("commands"), list):
                commands = [
                    list(item)
                    for item in previous["commands"]
                    if isinstance(item, list)
                ]
        except json.JSONDecodeError:
            stages = {}
    command = _relative_command([sys.executable, *sys.argv])
    commands.append(command)
    stage_list = (
        ["apnea", "synthetic", "mimic", "long", "threshold"]
        if stage_arg == "all"
        else [stage_arg]
    )
    status = "ok"
    try:
        for stage in stage_list:
            stage_started = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            if stage == "apnea":
                result = run_apnea(
                    config,
                    run_dir / "apnea",
                    data_dir=Path(args.data) / "apnea-ecg",
                    tables_dir=Path(args.tables),
                    workers=args.workers,
                )
            elif stage == "synthetic":
                result = run_synthetic(
                    config,
                    run_dir / "synthetic",
                    workers=args.workers,
                )
            elif stage == "mimic":
                result = run_mimic(
                    config,
                    run_dir / "mimic",
                    windows_path=Path(args.windows),
                    segments_path=Path(args.segments),
                    workers=args.workers,
                )
            elif stage == "long":
                result = run_long(
                    config,
                    run_dir / "long",
                    segments_path=Path(args.segments),
                    records_path=Path(args.records),
                    batch_dir=Path(args.batch),
                    workers=args.workers,
                )
            else:
                result = run_threshold(
                    config,
                    run_dir,
                    config_path=config_path,
                    protocol_path=protocol_path,
                    workers=args.workers,
                )
            elapsed = time.perf_counter() - t0
            stage_finished = datetime.now(UTC).isoformat()
            processing_mode = (
                "serial"
                if stage == "threshold" or args.workers <= 1
                else "process_pool"
            )
            processing_modes[stage] = processing_mode
            stage_timings[stage] = {
                "status": "ok",
                "started_at": stage_started,
                "finished_at": stage_finished,
                "elapsed_s": elapsed,
                "processing_mode": processing_mode,
                "command": command,
            }
            stages[stage] = {
                "status": "ok",
                "elapsed_s": elapsed,
                "processing_mode": processing_mode,
                "result": result,
            }
            _write_manifest(
                run_dir,
                run_id=args.run_id,
                config_path=config_path,
                protocol_path=protocol_path,
                config=config,
                stages=stages,
                started_at=started_at,
                old_before=old_before,
                old_after=(_old_results_hash() if stage == stage_list[-1] else None),
                status="running",
                commands=commands,
                stage_timings=stage_timings,
                processing_modes=processing_modes,
            )
    except Exception:
        status = "failed"
        raise
    finally:
        _write_manifest(
            run_dir,
            run_id=args.run_id,
            config_path=config_path,
            protocol_path=protocol_path,
            config=config,
            stages=stages,
            started_at=started_at,
            old_before=old_before,
            old_after=_old_results_hash(),
            status=status,
            commands=commands,
            stage_timings=stage_timings,
            processing_modes=processing_modes,
        )
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "run_dir": str(run_dir),
                "status": status,
                "stages": list(stages),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
