#!/usr/bin/env python3
"""Выбор порога accept_threshold v2 на размеченной синтетике.

Критерий и минимум покрытия читаются из заранее записанного
``results/v2/20261219-v2/ppg/threshold_criterion.json``. Сетка включает
прежние 0.65 и 0.85, промежуточные значения и отдельный режим no_rejection.
Выбранный порог записывается в configs/v2.json (rejection_v2.accept_threshold),
после чего фиксируется SHA-256 конфигурации в frozen_params.json.

Скрипт относится к опыту от 19 декабря. Он перезаписывает указанный
конфиг и таблицы. Для повторного расчёта используйте копию конфигурации
и отдельные --out и --docs. Для текущего опыта используйте run_next.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.detection import intervals  # noqa: E402
from vkr.evaluation_v2 import (  # noqa: E402
    aggregate_counts,
    evaluate_rr,
    flatten_counts,
    flatten_metrics,
    metrics_from_counts,
)
from vkr.interval_rejection import (  # noqa: E402
    assess_intervals_multi,
)
from vkr.rejection import assess  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/ppg"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/ppg"


def _load_synthetic_module():
    path = ROOT / "scripts/evaluate_synthetic.py"
    spec = importlib.util.spec_from_file_location("evaluate_synthetic", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("не удалось загрузить evaluate_synthetic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _v2_labels(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any],
    ix: np.ndarray,
    threshold: float,
) -> np.ndarray:
    results = assess_intervals_multi(
        x,
        peaks,
        fs,
        config,
        [float(threshold)],
        other_peaks=None,
        breaks=None,
        ppg_ok=False,
    )[float(threshold)]
    by_end = {int(r.end): r.decision.label for r in results}
    return np.array(
        [by_end.get(int(peaks[i + 1]), "start_or_gap") for i in ix], dtype=object
    )


def _labels_by_threshold(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any],
    ix: np.ndarray,
    grid: list[float],
) -> dict[float, np.ndarray]:
    multi = assess_intervals_multi(
        x, peaks, fs, config, grid, other_peaks=None, breaks=None, ppg_ok=False
    )
    out: dict[float, np.ndarray] = {}
    for threshold in grid:
        by_end = {int(r.end): r.decision.label for r in multi[float(threshold)]}
        out[float(threshold)] = np.array(
            [by_end.get(int(peaks[i + 1]), "start_or_gap") for i in ix], dtype=object
        )
    return out


def _prepare_cases(
    config: dict[str, Any], grid: list[float]
) -> tuple[list[dict], list[dict]]:
    synthetic = _load_synthetic_module()
    peak_cases: list[dict[str, Any]] = []
    wave_cases: list[dict[str, Any]] = []
    for fs in config["rates"]:
        for name, case in synthetic.peak_cases(fs).items():
            x = case["x"]
            truth = case["truth"]
            proposals = case["proposals"]
            ix, rr = intervals(proposals, x[:, 0], fs)
            score, _ = assess(x, proposals, fs, False)
            legacy = np.minimum(score[ix], score[ix + 1]) if len(ix) else np.array([])
            peak_cases.append(
                {
                    "fs": fs,
                    "name": name,
                    "x": x,
                    "truth": truth,
                    "proposals": proposals,
                    "ix": ix,
                    "rr": rr,
                    "legacy": legacy,
                    "labels_by_threshold": _labels_by_threshold(
                        x, proposals, fs, config, ix, grid
                    ),
                }
            )
        for case in synthetic.waveform_cases(fs, config):
            x = case["y"]
            truth = case["truth"]
            ix, rr = intervals(truth, x[:, 0], fs)
            score, _ = assess(x, truth, fs, False)
            legacy = np.minimum(score[ix], score[ix + 1]) if len(ix) else np.array([])
            corrupted = synthetic._corrupted_interval_mask(
                truth, ix, case["start"], case["stop"]
            )
            wave_cases.append(
                {
                    "fs": fs,
                    "kind": case["kind"],
                    "variant": case["variant"],
                    "level": case["level"],
                    "x": x,
                    "truth": truth,
                    "ix": ix,
                    "rr": rr,
                    "legacy": legacy,
                    "corrupted": corrupted,
                    "labels_by_threshold": _labels_by_threshold(
                        x, truth, fs, config, ix, grid
                    ),
                }
            )
    return peak_cases, wave_cases


def _evaluate_threshold(
    threshold: float,
    config: dict[str, Any],
    peak_cases: list[dict],
    wave_cases: list[dict],
) -> dict[str, Any]:
    tolerance = float(config["tolerance_ms"])
    peak_counts: list[dict[str, Any]] = []
    wave_counts: list[dict[str, Any]] = []
    accepted_corrupted = 0
    corrupted_total = 0
    for case in peak_cases:
        labels = case["labels_by_threshold"][float(threshold)]
        stages = {
            "v2": {
                "keep": labels == "accept",
                "review": labels == "review",
                "reject": labels == "reject",
            }
        }
        breaks = max(0, len(case["proposals"]) - 1) - len(case["ix"])
        result = evaluate_rr(
            case["truth"],
            case["proposals"],
            case["fs"],
            case["ix"],
            case["rr"],
            stages,
            complete=True,
            tolerance_ms=tolerance,
            breaks=breaks,
        )
        peak_counts.append(result["stages"]["v2"]["counts"])
    for case in wave_cases:
        labels = case["labels_by_threshold"][float(threshold)]
        keep = labels == "accept"
        review = labels == "review"
        stages = {"v2": {"keep": keep, "review": review, "reject": labels == "reject"}}
        breaks = max(0, len(case["truth"]) - 1) - len(case["ix"])
        result = evaluate_rr(
            case["truth"],
            case["truth"],
            case["fs"],
            case["ix"],
            case["rr"],
            stages,
            complete=True,
            tolerance_ms=tolerance,
            breaks=breaks,
        )
        wave_counts.append(result["stages"]["v2"]["counts"])
        accepted_corrupted += int((keep & case["corrupted"]).sum())
        corrupted_total += int(case["corrupted"].sum())
    peak_total = aggregate_counts(peak_counts, complete=True)
    wave_total = aggregate_counts(wave_counts, complete=True)
    combined = aggregate_counts(peak_counts + wave_counts, complete=True)
    peak_metrics = metrics_from_counts(peak_total)
    wave_metrics = metrics_from_counts(wave_total)
    combined_metrics = metrics_from_counts(combined)
    wrong_num = int(peak_total["bad"] + peak_total["unmatched_accepted"])
    errors = wrong_num + accepted_corrupted
    return {
        "threshold": threshold,
        "mode": "v2",
        "errors": errors,
        "wrong_num_peak": wrong_num,
        "accepted_corrupted_wave": accepted_corrupted,
        "corrupted_total_wave": corrupted_total,
        "peak": {"counts": peak_total, "metrics": peak_metrics},
        "wave": {"counts": wave_total, "metrics": wave_metrics},
        "combined": {"counts": combined, "metrics": combined_metrics},
    }


def _evaluate_no_rejection(
    config: dict[str, Any],
    peak_cases: list[dict],
    wave_cases: list[dict],
) -> dict[str, Any]:
    tolerance = float(config["tolerance_ms"])
    peak_counts: list[dict[str, Any]] = []
    wave_counts: list[dict[str, Any]] = []
    accepted_corrupted = 0
    corrupted_total = 0
    for case in peak_cases:
        stages = {
            "before": {
                "keep": np.ones(len(case["ix"]), dtype=bool),
                "review": np.zeros(len(case["ix"]), dtype=bool),
                "reject": np.zeros(len(case["ix"]), dtype=bool),
            }
        }
        result = evaluate_rr(
            case["truth"],
            case["proposals"],
            case["fs"],
            case["ix"],
            case["rr"],
            stages,
            complete=True,
            tolerance_ms=tolerance,
        )
        peak_counts.append(result["stages"]["before"]["counts"])
    for case in wave_cases:
        stages = {
            "before": {
                "keep": np.ones(len(case["ix"]), dtype=bool),
                "review": np.zeros(len(case["ix"]), dtype=bool),
                "reject": np.zeros(len(case["ix"]), dtype=bool),
            }
        }
        result = evaluate_rr(
            case["truth"],
            case["truth"],
            case["fs"],
            case["ix"],
            case["rr"],
            stages,
            complete=True,
            tolerance_ms=tolerance,
        )
        wave_counts.append(result["stages"]["before"]["counts"])
        accepted_corrupted += int(case["corrupted"].sum())
        corrupted_total += int(case["corrupted"].sum())
    peak_total = aggregate_counts(peak_counts, complete=True)
    wave_total = aggregate_counts(wave_counts, complete=True)
    combined = aggregate_counts(peak_counts + wave_counts, complete=True)
    peak_metrics = metrics_from_counts(peak_total)
    wave_metrics = metrics_from_counts(wave_total)
    combined_metrics = metrics_from_counts(combined)
    wrong_num = int(peak_total["bad"] + peak_total["unmatched_accepted"])
    errors = wrong_num + accepted_corrupted
    return {
        "threshold": None,
        "mode": "no_rejection",
        "errors": errors,
        "wrong_num_peak": wrong_num,
        "accepted_corrupted_wave": accepted_corrupted,
        "corrupted_total_wave": corrupted_total,
        "peak": {"counts": peak_total, "metrics": peak_metrics},
        "wave": {"counts": wave_total, "metrics": wave_metrics},
        "combined": {"counts": combined, "metrics": combined_metrics},
    }


def _row(item: dict[str, Any]) -> dict[str, Any]:
    combined = item["combined"]
    peak = item["peak"]
    wave = item["wave"]
    row: dict[str, Any] = {
        "mode": item["mode"],
        "version": "no_rejection" if item["mode"] == "no_rejection" else "v2",
        "threshold": "" if item["threshold"] is None else item["threshold"],
        "rejection_mode": (
            "no_rejection" if item["mode"] == "no_rejection" else "v2_ecg"
        ),
        "ppg_mode": "off",
        "detector": "known_peaks",
        "errors": item["errors"],
        "wrong_num_peak": item["wrong_num_peak"],
        "accepted_corrupted_wave": item["accepted_corrupted_wave"],
        "corrupted_total_wave": item["corrupted_total_wave"],
    }
    row.update(
        {f"combined_{k}": v for k, v in flatten_counts(combined["counts"]).items()}
    )
    row.update(
        {f"combined_{k}": v for k, v in flatten_metrics(combined["metrics"]).items()}
    )
    row.update({f"peak_{k}": v for k, v in flatten_counts(peak["counts"]).items()})
    row.update({f"peak_{k}": v for k, v in flatten_metrics(peak["metrics"]).items()})
    row.update({f"wave_{k}": v for k, v in flatten_counts(wave["counts"]).items()})
    row.update({f"wave_{k}": v for k, v in flatten_metrics(wave["metrics"]).items()})
    return row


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


def _git_head() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError, subprocess.CalledProcessError:
        return None
    return result.stdout.strip() or None


def _select(
    items: list[dict[str, Any]], min_coverage: float
) -> tuple[dict[str, Any] | None, bool]:
    candidates = [
        item
        for item in items
        if item["mode"] == "v2"
        and item["combined"]["metrics"]["coverage"]["value"] is not None
        and item["combined"]["metrics"]["coverage"]["value"] >= min_coverage
    ]
    if not candidates:
        return None, False
    candidates.sort(
        key=lambda item: (
            item["errors"],
            -float(item["combined"]["metrics"]["coverage"]["value"]),
            float(item["threshold"]),
        )
    )
    return candidates[0], True


def run(
    config_path: Path,
    out_dir: Path,
    docs_dir: Path,
    criterion_path: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    criterion = json.loads(criterion_path.read_text())
    min_coverage = float(criterion["min_coverage"])
    grid = [float(v) for v in criterion["grid"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    peak_cases, wave_cases = _prepare_cases(config, grid)
    items: list[dict[str, Any]] = []
    for threshold in grid:
        items.append(_evaluate_threshold(threshold, config, peak_cases, wave_cases))
    if criterion.get("include_no_rejection", True):
        items.append(_evaluate_no_rejection(config, peak_cases, wave_cases))
    selected, criterion_met = _select(items, min_coverage)
    if selected is None:
        # Явно фиксируем невозможность сравнения: берём максимальное покрытие.
        v2_items = [item for item in items if item["mode"] == "v2"]
        selected = max(
            v2_items,
            key=lambda item: float(item["combined"]["metrics"]["coverage"]["value"]),
        )
    chosen_threshold = float(selected["threshold"])
    config["rejection_v2"]["accept_threshold"] = chosen_threshold
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    rows = [_row(item) for item in items]
    _write_csv(out_dir / "threshold_grid.csv", rows)
    _write_csv(docs_dir / "threshold_grid.csv", rows)
    grid_payload = {
        "criterion": criterion,
        "criterion_met": criterion_met,
        "selected_threshold": chosen_threshold,
        "selected_mode": selected["mode"],
        "selected": selected,
        "grid": items,
    }
    (out_dir / "threshold_grid.json").write_text(
        json.dumps(grid_payload, ensure_ascii=False, indent=2) + "\n"
    )
    (docs_dir / "threshold_grid.json").write_text(
        json.dumps(grid_payload, ensure_ascii=False, indent=2) + "\n"
    )
    frozen = {
        "config": os.path.relpath(config_path, ROOT),
        "config_sha256": config_sha256,
        "threshold": chosen_threshold,
        "criterion": os.path.relpath(criterion_path, ROOT),
        "criterion_met": criterion_met,
        "git_head": _git_head(),
        "timestamp": datetime.now(UTC).isoformat(),
        "grid": grid,
        "selected_errors": selected["errors"],
        "selected_coverage": selected["combined"]["metrics"]["coverage"]["value"],
    }
    (out_dir / "frozen_params.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2) + "\n"
    )
    (docs_dir / "frozen_params.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2) + "\n"
    )
    (docs_dir / "threshold_criterion.json").write_text(
        json.dumps(criterion, ensure_ascii=False, indent=2) + "\n"
    )
    return {
        "selected_threshold": chosen_threshold,
        "criterion_met": criterion_met,
        "config_sha256": config_sha256,
        "frozen": frozen,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument(
        "--criterion",
        default=str(DEFAULT_OUT / "threshold_criterion.json"),
    )
    args = parser.parse_args()
    result = run(
        Path(args.config),
        Path(args.out),
        Path(args.docs),
        Path(args.criterion),
    )
    print(
        json.dumps(
            {
                "selected_threshold": result["selected_threshold"],
                "criterion_met": result["criterion_met"],
                "config_sha256": result["config_sha256"],
                "frozen": result["frozen"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
