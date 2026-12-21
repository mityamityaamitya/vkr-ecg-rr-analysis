#!/usr/bin/env python3
"""Способ 1: известные пики на синтетической ЭКГ.

Проверяются два независимых вида порчи:
1) контролируемая порча списка предложенных пиков (удаление, вставка, сдвиг,
   пропуск на краю) при неизменной ЭКГ;
2) порча самой волны (плоский участок, насыщение, шум, ослабление, инверсия,
   ступенька, потеря контакта, движение, дыхание, слабый сигнал) при известных
   координатах пиков.

Для каждого случая сравниваются no_rejection, legacy (порог 0.65) и v2
(accept/reject/review; review не считается выданным RR и показывается отдельно).
Все метрики сохраняют числитель и знаменатель; при пустом знаменателе в
таблицах выводится «нет оценки».

Пример:
    PYTHONPATH=src python scripts/evaluate_synthetic.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.detection import detect, intervals  # noqa: E402
from vkr.evaluation_v2 import (  # noqa: E402
    aggregate_counts,
    evaluate_rr,
    flatten_counts,
    flatten_metrics,
    metrics_from_counts,
    stage_masks,
)
from vkr.interval_rejection import (  # noqa: E402
    assess_intervals_multi,
    rejection_params,
)
from vkr.noise import variants_v2  # noqa: E402
from vkr.rejection import assess  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs/v2.json"
DEFAULT_OUT = ROOT / "results/v2/20261219-v2/evaluation/synthetic"
DEFAULT_DOCS = ROOT / "docs/results/v2/20261219-v2/evaluation/synthetic"


def make_synthetic(
    fs: int,
    seconds: int = 30,
    seed: int = 20261219,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Синтетическая ЭКГ с известными пиками, переменным ритмом и формой.

    Ритм: базовая частота около 75 уд/мин с дыхательной вариабельностью,
    короткими и длинными интервалами; около индексов 10 и 15 зафиксированы
    интервалы по 0.8 с, чтобы удаление пика давало 1600 мс. Форма комплексов
    меняется по амплитуде и ширине, добавлены зубец T, дрейф и небольшой шум.
    """
    rng = np.random.default_rng(seed + fs)
    n = fs * seconds
    t = np.arange(n, dtype=float) / fs
    peaks: list[int] = [int(round(0.5 * fs))]
    rr_values: list[float] = []
    beat = 0
    while True:
        if beat in (9, 10, 14, 15):
            rr = 0.8
        else:
            rr = 0.8 + 0.08 * np.sin(2 * np.pi * 0.22 * t[peaks[-1]] + 0.4)
            rr += float(rng.normal(0.0, 0.015))
            if beat == 20:
                rr = 1.35
            elif beat == 26:
                rr = 0.62
            rr = float(np.clip(rr, 0.55, 1.05))
        nxt = peaks[-1] + int(round(rr * fs))
        if nxt >= n - int(0.35 * fs):
            break
        peaks.append(nxt)
        rr_values.append(rr)
        beat += 1
    truth = np.asarray(peaks, dtype=int)
    y = 0.03 * np.sin(2 * np.pi * 0.25 * t) + 0.01 * np.sin(2 * np.pi * 0.05 * t)
    meta: list[dict[str, float]] = []
    for k, p in enumerate(truth):
        amp = float(
            np.clip(
                0.95 + 0.25 * np.sin(2 * np.pi * 0.11 * k) + rng.normal(0, 0.04),
                0.55,
                1.35,
            )
        )
        width = float(
            np.clip(
                0.022 + 0.004 * np.sin(2 * np.pi * 0.07 * k) + rng.normal(0, 0.001),
                0.016,
                0.03,
            )
        )
        t_amp = 0.18 * amp
        t_width = 0.05
        delay = 0.24
        y += amp * np.exp(-0.5 * ((t - p / fs) / width) ** 2)
        y += t_amp * np.exp(-0.5 * ((t - p / fs - delay) / t_width) ** 2)
        meta.append({"amplitude": amp, "width_s": width, "polarity": 1.0})
    y += rng.normal(0.0, 0.004, n)
    return y[:, None], truth, {"rr_s": rr_values, "beats": meta}


def make_pause_ecg(
    fs: int, seconds: int = 30, seed: int = 20261219
) -> tuple[np.ndarray, np.ndarray]:
    """Контроль: реальная пауза 1.6 с без потери сигнала."""
    rng = np.random.default_rng(seed + fs + 17)
    n = fs * seconds
    t = np.arange(n, dtype=float) / fs
    peaks: list[int] = [int(round(0.5 * fs))]
    while True:
        rr = 1.6 if len(peaks) == 11 else 0.8
        nxt = peaks[-1] + int(round(rr * fs))
        if nxt >= n - int(0.35 * fs):
            break
        peaks.append(nxt)
    truth = np.asarray(peaks, dtype=int)
    y = 0.02 * np.sin(2 * np.pi * 0.32 * t)
    for p in truth:
        y += np.exp(-0.5 * ((t - p / fs) / 0.022) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p / fs - 0.24) / 0.05) ** 2)
    y += rng.normal(0.0, 0.003, n)
    return y[:, None], truth


def make_polarity_ecg(
    fs: int, seconds: int = 30, seed: int = 20261219
) -> tuple[np.ndarray, np.ndarray]:
    """Контроль формы: часть комплексов инвертирована, ритм ровный."""
    rng = np.random.default_rng(seed + fs + 29)
    n = fs * seconds
    t = np.arange(n, dtype=float) / fs
    truth = np.arange(int(0.5 * fs), n - int(0.35 * fs), int(round(0.8 * fs)))
    y = 0.02 * np.sin(2 * np.pi * 0.25 * t)
    for k, p in enumerate(truth):
        sign = -1.0 if k % 5 == 2 else 1.0
        y += sign * np.exp(-0.5 * ((t - p / fs) / 0.022) ** 2)
        y += sign * 0.18 * np.exp(-0.5 * ((t - p / fs - 0.24) / 0.05) ** 2)
    y += rng.normal(0.0, 0.003, n)
    return y[:, None], truth


def peak_cases(fs: int, seed: int = 20261219) -> dict[str, dict[str, Any]]:
    x, truth, _ = make_synthetic(fs, seed=seed)
    cases: dict[str, dict[str, Any]] = {}
    cases["clean"] = {"x": x, "truth": truth, "proposals": truth.copy()}
    cases["deleted_peak"] = {
        "x": x,
        "truth": truth,
        "proposals": np.delete(truth, 10),
    }
    cases["two_misses"] = {
        "x": x,
        "truth": truth,
        "proposals": np.delete(truth, [10, 15]),
    }
    false = int(truth[10] + 0.4 * fs)
    cases["inserted_false_peak"] = {
        "x": x,
        "truth": truth,
        "proposals": np.insert(truth, 11, false),
    }
    shifted = truth.copy()
    shifted[10] += int(round(0.06 * fs))
    cases["shifted_60ms"] = {"x": x, "truth": truth, "proposals": shifted}
    shifted_out = truth.copy()
    shifted_out[10] += int(round(0.15 * fs))
    cases["shifted_150ms"] = {"x": x, "truth": truth, "proposals": shifted_out}
    cases["edge_miss_first"] = {
        "x": x,
        "truth": truth,
        "proposals": truth[1:].copy(),
    }
    cases["edge_miss_last"] = {
        "x": x,
        "truth": truth,
        "proposals": truth[:-1].copy(),
    }
    # Контроли: реальная вариабельность, амплитуда, инверсия, пауза, край блока.
    cases["irregular_rhythm"] = {"x": x, "truth": truth, "proposals": truth.copy()}
    xa = x.copy()
    xa[int(truth[len(truth) // 2]) :] *= 0.5
    cases["amplitude_change"] = {"x": xa, "truth": truth, "proposals": truth.copy()}
    cases["inversion"] = {"x": -x, "truth": truth, "proposals": truth.copy()}
    xp, tp = make_pause_ecg(fs, seed=seed)
    cases["single_long_interval"] = {"x": xp, "truth": tp, "proposals": tp.copy()}
    xpol, tpol = make_polarity_ecg(fs, seed=seed)
    cases["polarity_variation"] = {
        "x": xpol,
        "truth": tpol,
        "proposals": tpol.copy(),
    }
    off = int(truth[0] - int(0.05 * fs))
    end = int(truth[-1] + int(0.05 * fs) + 1)
    pe = truth - off
    cases["block_edge"] = {"x": x[off:end], "truth": pe, "proposals": pe.copy()}
    return cases


def waveform_cases(
    fs: int, config: dict[str, Any], seed: int = 20261219
) -> list[dict[str, Any]]:
    """Сценарии порчи волны: variants_v2 и собственные контролируемые искажения."""
    x, truth, _ = make_synthetic(fs, seed=seed)
    out: list[dict[str, Any]] = []
    for y, tag, details in variants_v2(x, fs, f"synthetic{fs}", config, peaks=truth):
        if tag["kind"] == "control":
            out.append(
                {
                    "kind": "control",
                    "variant": "control",
                    "level": 0.0,
                    "target": "none",
                    "y": y,
                    "truth": truth,
                    "start": None,
                    "stop": None,
                    "details": details,
                }
            )
            continue
        d = details[0]
        out.append(
            {
                "kind": tag["kind"],
                "variant": tag["variant"],
                "level": float(tag["level"]),
                "target": tag["target"],
                "y": y,
                "truth": truth,
                "start": int(d["start"]),
                "stop": int(d["stop"]),
                "details": details,
            }
        )
    # Собственные искажения, которых нет в variants_v2.
    n = len(x)
    rng = np.random.default_rng(seed + fs)
    a, b = n // 3, n // 3 + fs
    own: list[tuple[str, np.ndarray, int | None, int | None]] = []
    own.append(("inversion", -x, None, None))
    xa = x.copy()
    xa[n // 2 :] *= 0.5
    own.append(("amplitude_change", xa, n // 2, n))
    for snr_db in (6.0, 0.0):
        s = x[:, 0] - x[:, 0].mean()
        noise = rng.normal(0.0, 1.0, n)
        pu = float(np.mean(s**2))
        pn = float(np.mean(noise**2))
        noise *= np.sqrt(pu / (10.0 ** (snr_db / 10.0)) / pn)
        own.append((f"noise_{int(snr_db)}db", (x[:, 0] + noise)[:, None], 0, n))
    flat = x.copy()
    flat[a:b, 0] = float(np.median(x[:, 0]))
    own.append(("flat_1s", flat, a, b))
    sat = x.copy()
    lo, hi = np.percentile(x[:, 0], [10, 90])
    sat[a:b, 0] = np.clip(sat[a:b, 0], lo, hi)
    own.append(("saturation_1s", sat, a, b))
    rails = x.copy()
    lo_g, hi_g = float(x[:, 0].min()), float(x[:, 0].max())
    mid = (a + b) // 2
    rails[a:mid, 0] = lo_g
    rails[mid:b, 0] = hi_g
    own.append(("saturation_rails_1s", rails, a, b))
    drop = x.copy()
    drop[a:b, 0] = np.nan
    own.append(("dropout_1s", drop, a, b))
    step = x.copy()
    step[a:b, 0] += 3.0 * float(np.std(x[:, 0]))
    own.append(("step_1s", step, a, b))
    for name, y, start, stop in own:
        out.append(
            {
                "kind": "own",
                "variant": name,
                "level": 0.0,
                "target": "ecg",
                "y": y,
                "truth": truth,
                "start": start,
                "stop": stop,
                "details": [],
            }
        )
    return out


def _legacy_scores(
    x: np.ndarray, proposals: np.ndarray, fs: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    sc, _ = assess(x, proposals, fs, False)
    ix, _ = intervals(proposals, x[:, 0], fs)
    if len(ix) == 0:
        return ix, np.array([], dtype=float)
    return ix, np.minimum(sc[ix], sc[ix + 1])


def _v2_labels(
    x: np.ndarray,
    proposals: np.ndarray,
    fs: int,
    config: dict[str, Any],
    ix: np.ndarray,
    threshold: float | None = None,
) -> np.ndarray:
    params = rejection_params(config)
    t = float(params["accept_threshold"] if threshold is None else threshold)
    results = assess_intervals_multi(
        x, proposals, fs, config, [t], other_peaks=None, breaks=None, ppg_ok=False
    )[t]
    by_end = {int(r.end): r.decision.label for r in results}
    labels = np.full(len(ix), "start_or_gap", dtype=object)
    for k, i in enumerate(ix):
        end = int(proposals[i + 1])
        if end in by_end:
            labels[k] = by_end[end]
    return labels


def _stage_meta(
    stage: str, config: dict[str, Any] | None, detector: str
) -> dict[str, Any]:
    config = config or {}
    if stage == "before":
        return {
            "version": "no_rejection",
            "threshold": 0.0,
            "rejection_mode": "no_rejection",
            "ppg_mode": "off",
            "detector": detector,
        }
    if stage == "legacy":
        return {
            "version": "legacy",
            "threshold": float(config["threshold"]),
            "rejection_mode": "legacy",
            "ppg_mode": "off",
            "detector": detector,
        }
    return {
        "version": "v2",
        "threshold": float(rejection_params(config)["accept_threshold"]),
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "detector": detector,
    }


def evaluate_case(
    x: np.ndarray,
    truth: np.ndarray,
    proposals: np.ndarray,
    fs: int,
    config: dict[str, Any],
    *,
    complete: bool = True,
) -> dict[str, Any]:
    threshold = float(config["threshold"])
    v2_threshold = float(rejection_params(config)["accept_threshold"])
    ix, rr = intervals(proposals, x[:, 0], fs)
    _, legacy_score = _legacy_scores(x, proposals, fs, threshold)
    labels = _v2_labels(x, proposals, fs, config, ix, threshold=v2_threshold)
    stages = stage_masks(labels, legacy_score, threshold)
    breaks = max(0, len(proposals) - 1) - len(ix)
    return evaluate_rr(
        truth,
        proposals,
        fs,
        ix,
        rr,
        stages,
        complete=complete,
        tolerance_ms=float(config["tolerance_ms"]),
        breaks=breaks,
    )


def _corrupted_interval_mask(
    peaks: np.ndarray, ix: np.ndarray, start: int | None, stop: int | None
) -> np.ndarray:
    if start is None or stop is None:
        return np.zeros(len(ix), dtype=bool)
    mask = np.zeros(len(ix), dtype=bool)
    for k, i in enumerate(ix):
        a, b = int(peaks[i]), int(peaks[i + 1])
        mask[k] = a < stop and b > start
    return mask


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


def _plot_peak_case(
    path: Path,
    x: np.ndarray,
    truth: np.ndarray,
    proposals: np.ndarray,
    fs: int,
    config: dict[str, Any],
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ix, _ = intervals(proposals, x[:, 0], fs)
    labels = _v2_labels(x, proposals, fs, config, ix)
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(t, x[:, 0], color="0.35", lw=0.8, label="ЭКГ")
    ax.plot(
        truth / fs,
        np.interp(truth, np.arange(len(x)), x[:, 0]),
        "o",
        ms=4,
        color="tab:green",
        label="истина",
    )
    ax.plot(
        proposals / fs,
        np.interp(proposals, np.arange(len(x)), x[:, 0]),
        "x",
        ms=5,
        color="tab:blue",
        label="предложения",
    )
    colors = {"accept": "tab:green", "reject": "tab:red", "review": "tab:orange"}
    for k, i in enumerate(ix):
        a, b = proposals[i] / fs, proposals[i + 1] / fs
        ax.axvspan(a, b, color=colors.get(str(labels[k]), "0.8"), alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("мВ")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_waveform_examples(
    path: Path,
    cases: list[dict[str, Any]],
    fs: int,
    config: dict[str, Any],
    names: list[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [c for c in cases if c["variant"] in names]
    if not selected:
        return
    fig, axes = plt.subplots(
        len(selected), 1, figsize=(12, 2.2 * len(selected)), sharex=True
    )
    if len(selected) == 1:
        axes = [axes]
    for ax, case in zip(axes, selected):
        x = case["y"]
        truth = case["truth"]
        t = np.arange(len(x)) / fs
        ax.plot(t, x[:, 0], color="0.35", lw=0.8)
        ax.plot(
            truth / fs,
            np.interp(truth, np.arange(len(x)), np.nan_to_num(x[:, 0])),
            "o",
            ms=3,
            color="tab:green",
        )
        if case["start"] is not None and case["stop"] is not None:
            ax.axvspan(
                case["start"] / fs, case["stop"] / fs, color="tab:red", alpha=0.12
            )
        ax.set_title(f"{case['kind']} / {case['variant']} (уровень {case['level']})")
        ax.set_ylabel("мВ")
    axes[-1].set_xlabel("Время, с")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(config_path: Path, out_dir: Path, docs_dir: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    threshold = float(config["threshold"])
    v2_threshold = float(rejection_params(config)["accept_threshold"])
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    peak_rows: list[dict[str, Any]] = []
    wave_rows: list[dict[str, Any]] = []
    detector_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "config": str(config_path),
        "threshold": threshold,
        "legacy_threshold": threshold,
        "v2_threshold": v2_threshold,
        "rates": config["rates"],
        "peak_corruption": {},
        "waveform_corruption": {},
        "detector_waveform": {},
    }
    for fs in config["rates"]:
        cases = peak_cases(fs)
        for name, case in cases.items():
            result = evaluate_case(
                case["x"], case["truth"], case["proposals"], fs, config, complete=True
            )
            for stage, data in result["stages"].items():
                row = {
                    "fs": fs,
                    "case": name,
                    "stage": stage,
                    **_stage_meta(stage, config, "proposals"),
                    **flatten_counts(data["counts"]),
                    **flatten_metrics(data["metrics"]),
                }
                peak_rows.append(row)
            summary["peak_corruption"].setdefault(str(fs), {})[name] = {
                "peaks": result["peaks"],
                "stages": result["stages"],
            }
            if name in (
                "deleted_peak",
                "inserted_false_peak",
                "two_misses",
                "irregular_rhythm",
                "amplitude_change",
                "inversion",
            ):
                _plot_peak_case(
                    out_dir / f"peak_{name}_{fs}.png",
                    case["x"],
                    case["truth"],
                    case["proposals"],
                    fs,
                    config,
                    f"{name}, fs={fs} Гц",
                )
        # Порча волны: изоляция браковщика на известных пиках.
        wcases = waveform_cases(fs, config)
        for case in wcases:
            x = case["y"]
            truth = case["truth"]
            ix, rr = intervals(truth, x[:, 0], fs)
            _, legacy_score = _legacy_scores(x, truth, fs, threshold)
            labels = _v2_labels(x, truth, fs, config, ix, threshold=v2_threshold)
            stages = stage_masks(labels, legacy_score, threshold)
            breaks = max(0, len(truth) - 1) - len(ix)
            result = evaluate_rr(
                truth,
                truth,
                fs,
                ix,
                rr,
                stages,
                complete=True,
                tolerance_ms=float(config["tolerance_ms"]),
                breaks=breaks,
            )
            corrupted = _corrupted_interval_mask(truth, ix, case["start"], case["stop"])
            dropped = max(0, len(truth) - 1 - len(ix))
            for stage, data in result["stages"].items():
                keep = stages[stage]["keep"]
                review = stages[stage]["review"]
                row = {
                    "fs": fs,
                    "kind": case["kind"],
                    "variant": case["variant"],
                    "level": case["level"],
                    "target": case["target"],
                    "stage": stage,
                    **_stage_meta(stage, config, "known_peaks"),
                    "reference_intervals": max(0, len(truth) - 1),
                    "dropped_intervals": int(dropped),
                    "corrupted_intervals": int(corrupted.sum()),
                    "clean_intervals": int((~corrupted).sum()),
                    "accepted_corrupted": int((keep & corrupted).sum()),
                    "rejected_corrupted": int((~keep & ~review & corrupted).sum()),
                    "review_corrupted": int((review & corrupted).sum()),
                    "accepted_clean": int((keep & ~corrupted).sum()),
                    "rejected_clean": int((~keep & ~review & ~corrupted).sum()),
                    "review_clean": int((review & ~corrupted).sum()),
                    **flatten_counts(data["counts"]),
                    **flatten_metrics(data["metrics"]),
                }
                wave_rows.append(row)
            summary["waveform_corruption"].setdefault(str(fs), {})[
                f"{case['kind']}/{case['variant']}/{case['level']}"
            ] = {
                "reference_intervals": max(0, len(truth) - 1),
                "dropped_intervals": int(dropped),
                "corrupted_intervals": int(corrupted.sum()),
                "stages": result["stages"],
            }
            # Сквозная проверка: детекторы на искажённой волне.
            for method in ("xqrs", "neurokit"):
                try:
                    proposals = detect(x[:, 0], fs, method)
                except Exception as exc:  # pragma: no cover - защита от сбоя детектора
                    detector_rows.append(
                        {
                            "fs": fs,
                            "kind": case["kind"],
                            "variant": case["variant"],
                            "level": case["level"],
                            "method": method,
                            "stage": "error",
                            "error": str(exc),
                        }
                    )
                    continue
                det = evaluate_case(x, truth, proposals, fs, config, complete=True)
                for stage, data in det["stages"].items():
                    row = {
                        "fs": fs,
                        "kind": case["kind"],
                        "variant": case["variant"],
                        "level": case["level"],
                        "method": method,
                        "stage": stage,
                        **_stage_meta(stage, config, method),
                        **flatten_counts(data["counts"]),
                        **flatten_metrics(data["metrics"]),
                    }
                    detector_rows.append(row)
                summary["detector_waveform"].setdefault(str(fs), {}).setdefault(
                    f"{case['kind']}/{case['variant']}/{case['level']}", {}
                )[method] = det
        _plot_waveform_examples(
            out_dir / f"waveform_examples_{fs}.png",
            wcases,
            fs,
            config,
            [
                "flat",
                "saturation",
                "dropout",
                "motion",
                "breathing",
                "attenuation",
                "inversion",
                "noise_6db",
            ],
        )
    _write_csv(out_dir / "peak_corruption.csv", peak_rows)
    _write_csv(out_dir / "waveform_corruption.csv", wave_rows)
    _write_csv(out_dir / "waveform_detector.csv", detector_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    # Компактная сводка для docs.
    compact = {
        "config": str(config_path),
        "threshold": threshold,
        "legacy_threshold": threshold,
        "v2_threshold": v2_threshold,
        "rates": config["rates"],
        "peak_corruption": {},
        "waveform_corruption": {},
    }
    for fs, cases in summary["peak_corruption"].items():
        compact["peak_corruption"][fs] = {}
        for name, data in cases.items():
            compact["peak_corruption"][fs][name] = {
                stage: {
                    "counts": stage_data["counts"],
                    "metrics": {
                        key: {
                            "numerator": m["numerator"],
                            "denominator": m["denominator"],
                            "value": m["value"],
                            "status": m["status"],
                        }
                        for key, m in stage_data["metrics"].items()
                    },
                }
                for stage, stage_data in data["stages"].items()
            }
    compact["waveform_corruption"] = [
        {
            "fs": row["fs"],
            "kind": row["kind"],
            "variant": row["variant"],
            "level": row["level"],
            "stage": row["stage"],
            "reference_intervals": row["reference_intervals"],
            "dropped_intervals": row["dropped_intervals"],
            "corrupted_intervals": row["corrupted_intervals"],
            "accepted_corrupted": row["accepted_corrupted"],
            "rejected_corrupted": row["rejected_corrupted"],
            "review_corrupted": row["review_corrupted"],
            "accepted_clean": row["accepted_clean"],
            "rejected_clean": row["rejected_clean"],
            "review_clean": row["review_clean"],
        }
        for row in wave_rows
        if row["stage"] in ("legacy", "v2")
    ]
    detector_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in detector_rows:
        if row.get("stage") == "error":
            continue
        key = (row["fs"], row["kind"], row["method"], row["stage"])
        counts = {
            name.removeprefix("count_"): row[name]
            for name in row
            if name.startswith("count_") and name != "count_complete"
        }
        detector_groups.setdefault(key, []).append(counts)
    compact["detector_waveform"] = []
    for key, counts_list in sorted(detector_groups.items(), key=lambda v: str(v[0])):
        total = aggregate_counts(counts_list, complete=True)
        metrics = metrics_from_counts(total)
        compact["detector_waveform"].append(
            {
                "fs": key[0],
                "kind": key[1],
                "method": key[2],
                "stage": key[3],
                "counts": total,
                "metrics": {
                    name: {
                        "numerator": m["numerator"],
                        "denominator": m["denominator"],
                        "value": m["value"],
                        "status": m["status"],
                    }
                    for name, m in metrics.items()
                },
            }
        )
    (docs_dir / "summary.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2)
    )
    # Краткий MD с ключевыми числами.
    lines = [
        "# Синтетика: известные пики",
        "",
        f"Порог legacy: {threshold}. Допуск сопоставления: {config['tolerance_ms']} мс.",
        "",
        "## Порча списка пиков (полная разметка, wrong среди всех выданных)",
        "",
        "| fs | Случай | Этап | Выдано | Сопоставлено | Покрытие | MAE, мс | >50 мс | Несопоставлено принято | wrong | review_share |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fs, cases in summary["peak_corruption"].items():
        for name, data in cases.items():
            for stage in ("before", "legacy", "v2"):
                if stage not in data["stages"]:
                    continue
                c = data["stages"][stage]["counts"]
                m = data["stages"][stage]["metrics"]
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        fs,
                        name,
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
        "## Порча волны (известные пики, доля принятых среди затронутых интервалов)",
        "",
        "| fs | Вид | Вариант | Уровень | Затронуто | v2 принято | v2 отклонено | v2 review | legacy принято |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fs, cases in summary["waveform_corruption"].items():
        for name, data in cases.items():
            if name.startswith("control/"):
                continue
            # Числа по затронутым интервалам берём из CSV-строк.
            row_v2 = next(
                r
                for r in wave_rows
                if str(r["fs"]) == str(fs)
                and f"{r['kind']}/{r['variant']}/{r['level']}" == name
                and r["stage"] == "v2"
            )
            row_legacy = next(
                r
                for r in wave_rows
                if str(r["fs"]) == str(fs)
                and f"{r['kind']}/{r['variant']}/{r['level']}" == name
                and r["stage"] == "legacy"
            )
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    fs,
                    row_v2["kind"],
                    row_v2["variant"],
                    row_v2["level"],
                    row_v2["corrupted_intervals"],
                    row_v2["accepted_corrupted"],
                    row_v2["rejected_corrupted"],
                    row_v2["review_corrupted"],
                    row_legacy["accepted_corrupted"],
                )
            )
    (docs_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def _fmt(item: dict[str, Any]) -> str:
    value = item.get("value")
    if value is None:
        return "нет оценки"
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    args = parser.parse_args()
    summary = run(Path(args.config), Path(args.out), Path(args.docs))
    print(
        json.dumps(
            {
                "out": args.out,
                "docs": args.docs,
                "rates": summary["rates"],
                "peak_cases": {
                    fs: len(cases) for fs, cases in summary["peak_corruption"].items()
                },
                "waveform_cases": {
                    fs: len(cases)
                    for fs, cases in summary["waveform_corruption"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
