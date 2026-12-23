#!/usr/bin/env python3
"""Воспроизведение ошибок legacy-браковщика RR (этап P0).

Скрипт читает сохранённые потоки пиков и исходные сигналы, повторяет
решение старого браковщика на трёх длинных случаях и на синтетических
аналогах. Графики и сводка попадают в results/next/<run_id>/repro/
или в каталог, заданный через --out-dir.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vkr.data import header, read
from vkr.detection import artificial, detect, intervals
from vkr.rejection import assess, assess_intervals_for_mode, decision

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
TABLES = ROOT / "results/tables"
OUT = ROOT / "results/next/20261220-stage1/repro"
CONFIG = json.loads((ROOT / "configs/base.json").read_text())
V2_CONFIG = json.loads((ROOT / "configs/v2.json").read_text())
THRESHOLD = float(CONFIG["threshold"])

LONG_CASES = [
    {
        "segment": "3346682_0003",
        "method": "xqrs",
        "start": 5216,
        "end": 14673,
        "offset": 3375,
        "fs": 125,
        "path": DATA / "mimic3wdb-matched/p00/p000109/3346682_0003",
        "channels": ["II", "PLETH"],
        "expected_rr_s": 75.656,
        "min_flat_s": 70.0,
        "min_second_proposals": 0,
    },
    {
        "segment": "3034224_0060",
        "method": "neurokit",
        "start": 41875545,
        "end": 41890206,
        "offset": 38950625,
        "fs": 125,
        "path": DATA / "mimic3wdb-matched/p00/p000109/3034224_0060",
        "channels": ["II", "PLETH"],
        "expected_rr_s": 117.288,
        "min_flat_s": 0.0,
        "min_second_proposals": 100,
    },
    {
        "segment": "x30",
        "method": "neurokit",
        "start": 3160634,
        "end": 3165246,
        "offset": 0,
        "fs": 100,
        "path": DATA / "apnea-ecg/x30",
        "channels": ["ECG"],
        "expected_rr_s": 46.120,
        "min_flat_s": 30.0,
        "min_second_proposals": 0,
    },
]


def load_stream(segment: str) -> list[dict]:
    path = TABLES / "batch" / f"{segment}.csv.gz"
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def method_rows(stream: list[dict], method: str) -> list[dict]:
    return [row for row in stream if row["method"] == method]


def longest_identical_run(y: np.ndarray) -> tuple[int, int]:
    """Длина и начало самой длинной серии одинаковых подряд отсчётов."""
    if len(y) == 0:
        return 0, 0
    change = np.r_[True, y[1:] != y[:-1]]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, len(y)])
    k = int(lengths.argmax())
    return int(lengths[k]), int(starts[k])


OLD_HARD_REASONS = frozenset(
    {
        "flat",
        "near_constant",
        "low_variability",
        "saturation",
        "internal_candidate",
        "extra_peak",
    }
)
OLD_REVIEW_REASONS = frozenset(
    {
        "near_double_rr",
        "detector_disagreement",
        "neighbor_deficit",
        "short_pair_sum",
        "ppg_inconsistent",
        "ppg_missed_pulse",
        "edge_peak",
        "weak_internal_candidate",
        "low_shape_score",
        "borderline_score",
    }
)


def old_v2_decision(
    reasons: list[str] | tuple[str, ...],
    score: float | None,
    legacy_score: float | None,
) -> tuple[str, float, str]:
    """Восстановить решение v2 до исправления None -> shape_score=1.0.

    Нужно только для таблицы «раньше → теперь»; в логике решения не участвует.
    """
    params = V2_CONFIG["rejection_v2"]
    rs = [r for r in reasons if r != "insufficient_context"]
    if legacy_score is not None:
        old_score = float(score) if score is not None else float(legacy_score)
    else:
        components: list[float] = []
        if any(
            r in {"flat", "near_constant", "low_variability", "saturation"} for r in rs
        ):
            components.append(0.0)
        else:
            components.append(1.0)
        if any(
            r
            in {
                "near_double_rr",
                "detector_disagreement",
                "short_pair_sum",
                "neighbor_deficit",
            }
            for r in rs
        ):
            components.append(0.5)
        else:
            components.append(1.0)
        if "internal_candidate" in rs:
            components.append(0.0)
        elif "weak_internal_candidate" in rs:
            components.append(0.5)
        else:
            components.append(1.0)
        components.append(0.0 if "extra_peak" in rs else 1.0)
        if "ppg_inconsistent" in rs or (
            "ppg_missed_pulse" in rs and "internal_candidate" not in rs
        ):
            components.append(0.5)
        else:
            components.append(1.0)
        components.append(0.5 if "edge_peak" in rs else 1.0)
        components.append(1.0)  # старая подстановка shape_score=1.0
        old_score = float(min(components))
    if any(r in OLD_HARD_REASONS for r in rs):
        old_decision = "reject"
    elif any(r in OLD_REVIEW_REASONS for r in rs):
        old_decision = "review"
    elif old_score < float(params["reject_threshold"]):
        old_decision = "reject"
    elif old_score < float(params["accept_threshold"]):
        old_decision = "review"
        if "borderline_score" not in rs:
            rs = [*rs, "borderline_score"]
    else:
        old_decision = "accept"
    return old_decision, old_score, "|".join(rs)


def reconstruct_long_case(case: dict, stream: list[dict]) -> dict:
    """Повторяет блокировку experiment.blocks и решение legacy на сохранённых пиках."""
    fs = case["fs"]
    offset = case["offset"]
    method = case["method"]
    rows = method_rows(stream, method)
    samples = np.array([int(row["sample"]) for row in rows])
    end_idx = int(np.flatnonzero(samples == case["end"])[0])
    row = rows[end_idx]
    prev_row = rows[end_idx - 1]
    if int(prev_row["sample"]) != case["start"]:
        raise ValueError(f"Не найден предыдущий пик для {case['segment']}")

    _, n, _ = header(case["path"])
    w = fs * CONFIG["seconds"]
    r0 = case["start"] - offset
    r1 = case["end"] - offset
    block_start = (r1 // (20 * w)) * (20 * w)
    block_stop = min(n, block_start + 20 * w)
    a = max(0, block_start - CONFIG["context_s"] * fs)
    b = min(n, block_stop + CONFIG["context_s"] * fs)
    x = read(case["path"], a, b, case["channels"])

    saved = samples - offset
    saved_block = saved[(saved >= block_start) & (saved < block_stop)]
    peaks = saved_block - a
    prev = saved[saved < block_start]
    if len(prev) and prev[-1] >= a:
        peaks = np.r_[prev[-1] - a, peaks]

    redetect_matches = None
    try:
        detected = detect(x[:, 0], fs, method)
        detected = detected[(a + detected >= block_start) & (a + detected < block_stop)]
        redetect_matches = bool(np.array_equal(a + detected, saved_block))
    except ImportError:
        redetect_matches = None

    sc, reasons = assess(x, peaks, fs, False)
    ix, _ = intervals(peaks, x[:, 0], fs)
    j = np.flatnonzero(a + peaks == r1)
    if len(j) != 1:
        raise ValueError(f"Конечный пик не найден в блоке {case['segment']}")
    i = int(j[0]) - 1
    if a + peaks[i] != r0:
        raise ValueError(f"Начальный пик не совпал {case['segment']}")
    if i not in set(ix.tolist()):
        raise ValueError(f"Интервал пересекает разрыв {case['segment']}")

    score = float(min(sc[i], sc[i + 1]))
    dec = decision(i, sc, reasons, THRESHOLD)
    flat_len, flat_start_rel = longest_identical_run(x[r0 - a : r1 - a + 1, 0])
    flat_s = flat_len / fs
    flat_start = r0 + flat_start_rel

    other = "neurokit" if method == "xqrs" else "xqrs"
    other_samples = (
        np.array([int(r["sample"]) for r in method_rows(stream, other)]) - offset
    )
    second_count = int(((other_samples > r0) & (other_samples < r1)).sum())
    v2_results = assess_intervals_for_mode(
        x,
        peaks,
        fs,
        "v2_ecg",
        V2_CONFIG,
        other_peaks=other_samples - a,
        ppg_ok=False,
    )
    v2_target = [r for r in v2_results if r.start == r0 - a and r.end == r1 - a]
    v2 = v2_target[0] if v2_target else None

    return {
        "case": case,
        "x": x,
        "a": a,
        "peaks": peaks,
        "i": i,
        "score": score,
        "decision": dec,
        "saved_score": float(row["score"]),
        "saved_decision": row["decision"],
        "flat_s": flat_s,
        "flat_start": flat_start,
        "second_count": second_count,
        "redetect_matches": redetect_matches,
        "r0": r0,
        "r1": r1,
        "n": n,
        "v2_decision": v2.decision.label if v2 else None,
        "v2_score": float(v2.decision.score)
        if v2 and v2.decision.score is not None
        else None,
        "v2_reasons": "|".join(v2.decision.reasons) if v2 else "",
        "v2_legacy_score": v2.legacy_score if v2 else None,
        "v2_ppg_available": v2.ppg_available if v2 else None,
        "v2_ppg_requested": v2.ppg_requested if v2 else None,
        "v2_ppg_influenced": v2.ppg_influenced if v2 else None,
    }


def _plot_long_panel(
    ax,
    t: np.ndarray,
    y: np.ndarray,
    peaks: dict[str, np.ndarray],
    primary: str,
    other: str,
    r0: int,
    r1: int,
    flat_start: int,
    flat_s: float,
    fs: int,
    title: str,
):
    ax.plot(t, y, lw=0.7, color="#3d5a80", label="ЭКГ (исходная)")
    ax.axvspan(r0 / fs, r1 / fs, color="crimson", alpha=0.08, label="RR-интервал")
    if flat_s >= 1.0:
        ax.axvspan(
            flat_start / fs,
            (flat_start + flat_s * fs) / fs,
            color="darkorange",
            alpha=0.18,
            label="плоский участок",
        )
    names = {"xqrs": "XQRS", "neurokit": "NeuroKit2"}
    for method, marker, color, label in [
        (primary, "o", "crimson", f"{names[primary]} (основной детектор)"),
        (
            other,
            "v",
            "#1f77b4",
            f"{names[other]} (предложения второго детектора, не истина)",
        ),
    ]:
        p = peaks[method]
        if len(p):
            ax.scatter(
                p / fs,
                y[p - int(round(t[0] * fs))],
                s=22 if method == primary else 16,
                marker=marker,
                color=color,
                label=label,
                zorder=3,
            )
    ax.set_ylabel("ЭКГ, мВ")
    ax.grid(alpha=0.2)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=7, ncol=2)


def plot_long_case(result: dict, stream: list[dict], out_dir: Path) -> None:
    case = result["case"]
    fs = case["fs"]
    offset = case["offset"]
    r0, r1 = result["r0"], result["r1"]
    n = result["n"]
    pad = 5 * fs
    p0 = max(0, r0 - pad)
    p1 = min(n, r1 + pad)
    x = read(case["path"], p0, p1, case["channels"])
    t = np.arange(p0, p1) / fs
    peaks = {}
    for method in ("xqrs", "neurokit"):
        samples = (
            np.array([int(row["sample"]) for row in method_rows(stream, method)])
            - offset
        )
        peaks[method] = samples[(samples >= p0) & (samples < p1)]
    primary = case["method"]
    other = "neurokit" if primary == "xqrs" else "xqrs"
    flat_start = result["flat_start"]
    flat_s = result["flat_s"]
    rr_s = (r1 - r0) / fs
    v2_score_text = (
        f"{result['v2_score']:.4f}" if result["v2_score"] is not None else "нет оценки"
    )
    v2_text = (
        f"v2_ecg: {result['v2_decision']} (балл {v2_score_text}, "
        f"причины {result['v2_reasons']})"
        if result["v2_decision"]
        else "v2_ecg: нет"
    )
    info = (
        f"RR {rr_s:.3f} с; legacy: {result['decision']} "
        f"(балл {result['score']:.4f}, порог {THRESHOLD}); {v2_text}; "
        f"плоский участок {flat_s:.2f} с; "
        f"предложений второго детектора: {result['second_count']}"
    )

    def draw(zoom: bool) -> None:
        if zoom:
            if flat_s >= 1.0:
                center = flat_start + int(flat_s * fs / 2)
                z0 = max(r0, center - 5 * fs)
                z1 = min(r1, center + 5 * fs)
            else:
                other_inside = peaks[other][(peaks[other] > r0) & (peaks[other] < r1)]
                center = (
                    int(np.median(other_inside))
                    if len(other_inside)
                    else (r0 + r1) // 2
                )
                z0 = max(r0, center - 5 * fs)
                z1 = min(r1, center + 5 * fs)
            mask = (t >= z0 / fs) & (t <= z1 / fs)
            t_plot = t[mask]
            x_plot = x[mask]
            peaks_plot = {m: p[(p >= z0) & (p <= z1)] for m, p in peaks.items()}
            suffix = "zoom"
            title = f"{case['segment']} — крупный фрагмент"
        else:
            t_plot = t
            x_plot = x
            peaks_plot = peaks
            suffix = "overview"
            title = f"{case['segment']} — общий вид"
        nrows = 2 if x_plot.shape[1] > 1 else 1
        fig, axes = plt.subplots(
            nrows,
            1,
            figsize=(13, 2.8 * nrows + 1.4),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        _plot_long_panel(
            axes[0],
            t_plot,
            x_plot[:, 0],
            peaks_plot,
            primary,
            other,
            r0,
            r1,
            flat_start,
            flat_s,
            fs,
            title,
        )
        if nrows > 1:
            axes[1].plot(
                t_plot, x_plot[:, 1], lw=0.7, color="#b25421", label="PLETH (PPG)"
            )
            axes[1].set_ylabel("PLETH, NU")
            axes[1].grid(alpha=0.2)
            axes[1].legend(loc="upper right", fontsize=7)
        axes[-1].set_xlabel("Время от начала записи, с")
        fig.suptitle(info, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{case['segment']}_{suffix}.png", dpi=120)
        plt.close(fig)

    draw(False)
    draw(True)


def make_ecg(fs: int, seconds: int, peaks: np.ndarray) -> np.ndarray:
    t = np.arange(fs * seconds)
    y = 0.02 * np.sin(t / fs * 2)
    for p in peaks:
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2)
    return y[:, None]


def make_three_pulse_ecg(fs: int) -> np.ndarray:
    """Две секунды ЭКГ из трёх гауссовых импульсов 0.4, 1.0 и 1.6 с."""
    t = np.arange(2 * fs)
    y = np.zeros(len(t))
    for center in (0.4, 1.0, 1.6):
        y += np.exp(-0.5 * ((t - center * fs) / (0.022 * fs)) ** 2)
    return y[:, None]


def build_synthetic_cases(fs: int) -> list[dict]:
    x, truth = artificial(fs, 30)
    cases = []

    proposals = np.delete(truth, 10)
    cases.append(
        {
            "name": "deleted_peak",
            "x": x,
            "truth": truth,
            "proposals": proposals,
            "suspicious": [{"pair": 9, "label": "пропущен пик 10: RR 1600 мс"}],
            "notes": "удалён пик с индексом 10; истина и ЭКГ не изменены",
        }
    )

    false = int(truth[10] + 0.4 * fs)
    proposals = np.insert(truth, 11, false)
    cases.append(
        {
            "name": "inserted_false_peak",
            "x": x,
            "truth": truth,
            "proposals": proposals,
            "suspicious": [
                {"pair": 10, "label": "ложный пик: короткий RR"},
                {"pair": 11, "label": "ложный пик: короткий RR"},
            ],
            "notes": f"вставлен ложный пик в отсчёт {false} между истинными 10 и 11",
        }
    )

    proposals = np.delete(truth, [10, 15])
    cases.append(
        {
            "name": "two_misses",
            "x": x,
            "truth": truth,
            "proposals": proposals,
            "suspicious": [
                {"pair": 9, "label": "пропуск 10: RR 1600 мс"},
                {"pair": 13, "label": "пропуск 15: RR 1600 мс"},
            ],
            "notes": "удалены пики 10 и 15; два интервала по 1600 мс",
        }
    )

    rng = np.random.default_rng(0)
    rr = rng.uniform(0.55, 1.15, size=30)
    peaks = [fs // 2]
    for value in rr:
        nxt = peaks[-1] + int(round(value * fs))
        if nxt < fs * 30 - fs // 4:
            peaks.append(nxt)
    peaks = np.array(peaks)
    xi = make_ecg(fs, 30, peaks)
    k = int(np.diff(peaks).argmax())
    cases.append(
        {
            "name": "irregular_rhythm",
            "x": xi,
            "truth": peaks,
            "proposals": peaks,
            "suspicious": [{"pair": k, "label": "контроль: реальная вариабельность"}],
            "notes": "неравномерный ритм с реальными комплексами; контроль",
        }
    )

    peaks2 = list(truth[:11])
    nxt = int(truth[10] + 1.6 * fs)
    while nxt < fs * 30 - fs // 4:
        peaks2.append(nxt)
        nxt += int(0.8 * fs)
    peaks2 = np.array(peaks2)
    xl = make_ecg(fs, 30, peaks2)
    cases.append(
        {
            "name": "single_long_interval",
            "x": xl,
            "truth": peaks2,
            "proposals": peaks2,
            "suspicious": [
                {"pair": 10, "label": "единичный длинный RR 1600 мс без помех"}
            ],
            "notes": "реальная пауза 1600 мс без потери сигнала; контроль",
        }
    )

    xa = x.copy()
    cut = int(truth[15])
    xa[cut:] *= 0.5
    cases.append(
        {
            "name": "amplitude_change",
            "x": xa,
            "truth": truth,
            "proposals": truth,
            "suspicious": [
                {"pair": 15, "label": "перемена амплитуды x0.5 после пика 15"}
            ],
            "notes": "амплитуда комплексов после пика 15 уменьшена в 2 раза",
        }
    )

    xinv = -x
    cases.append(
        {
            "name": "inversion",
            "x": xinv,
            "truth": truth,
            "proposals": truth,
            "suspicious": [{"pair": 15, "label": "инверсия полярности всего сигнала"}],
            "notes": "полярность всего сигнала инвертирована",
        }
    )

    off = int(truth[0] - int(0.05 * fs))
    end = int(truth[-1] + int(0.05 * fs) + 1)
    xe = x[off:end]
    pe = truth - off
    cases.append(
        {
            "name": "block_edge",
            "x": xe,
            "truth": pe,
            "proposals": pe,
            "suspicious": [
                {"pair": 0, "label": "пик у левого края: left_incomplete"},
                {
                    "pair": len(pe) - 2,
                    "label": "пик у правого края: right_incomplete",
                },
            ],
            "notes": "первый и последний пики ближе 0.12 с к краю блока",
        }
    )

    # Сценарии этапа 1.1.
    x3 = make_three_pulse_ecg(fs)
    p3 = np.array([int(round(0.4 * fs)), int(round(1.6 * fs))])
    cases.append(
        {
            "name": "three_pulses_extreme_peaks",
            "x": x3,
            "truth": np.array([p3[0], fs, p3[1]]),
            "proposals": p3,
            "suspicious": [
                {
                    "pair": 0,
                    "label": "три гауссовых импульса: переданы только крайние пики, RR 1200 мс",
                }
            ],
            "notes": (
                "fs 100/125: центры 0.4, 1.0, 1.6 с, sigma 0.022 с; "
                "второй детектор и PPG не переданы"
            ),
        }
    )

    base_peaks = np.array(
        [100, 180, 260, 340, 420, 500, 580, 660, 740, 900, 980, 1060, 1140, 1220]
    )
    peaks_long = np.round(base_peaks * fs / 100).astype(int)
    x_long = make_ecg(fs, 15, peaks_long)
    cases.append(
        {
            "name": "long_rr_with_normal_neighbors",
            "x": x_long,
            "truth": peaks_long,
            "proposals": peaks_long,
            "suspicious": [
                {"pair": 7, "label": "соседний нормальный RR 800 мс"},
                {"pair": 8, "label": "длинный RR 1600 мс без потери сигнала"},
                {"pair": 9, "label": "соседний нормальный RR 800 мс"},
            ],
            "notes": "парный контроль: длинный RR 1.6 с с соседями 0.8 с",
        }
    )

    p_short = np.array([int(0.5 * fs), int(1.3 * fs)])
    cases.append(
        {
            "name": "short_segment",
            "x": make_ecg(fs, 3, p_short),
            "truth": p_short,
            "proposals": p_short,
            "suspicious": [{"pair": 0, "label": "короткий сегмент 3 с, два пика"}],
            "notes": "короткий сегмент: недостаточно контекста для legacy_score",
        }
    )

    p_short_long = np.array([int(0.5 * fs), int(2.1 * fs)])
    cases.append(
        {
            "name": "short_segment_long_rr",
            "x": make_ecg(fs, 4, p_short_long),
            "truth": p_short_long,
            "proposals": p_short_long,
            "suspicious": [
                {"pair": 0, "label": "короткий сегмент 4 с, длинный RR 1600 мс"}
            ],
            "notes": "короткий сегмент с длинным RR: дефицит соседей",
        }
    )

    p_flat = np.array(
        [int(1.0 * fs), int(3.0 * fs), int(5.0 * fs), int(7.0 * fs), int(9.0 * fs)]
    )
    x_flat = make_ecg(fs, 10, p_flat)
    x_flat[int(1.5 * fs) : int(2.6 * fs), 0] = 0.5
    cases.append(
        {
            "name": "flat_line",
            "x": x_flat,
            "truth": p_flat,
            "proposals": p_flat,
            "suspicious": [{"pair": 0, "label": "плоская линия внутри RR"}],
            "notes": "плоский участок 1.1 с внутри первого интервала",
        }
    )

    x_nan = x.copy()
    x_nan[int(truth[5]) + 1, 0] = np.nan
    cases.append(
        {
            "name": "gap_nan",
            "x": x_nan,
            "truth": truth,
            "proposals": truth,
            "suspicious": [
                {"pair": 5, "label": "пропуск NaN внутри RR: разрыв не в proposed"}
            ],
            "notes": "NaN в одном отсчёте; интервал через разрыв не строится",
        }
    )

    cases.append(
        {
            "name": "gap_breaks",
            "x": x,
            "truth": truth,
            "proposals": truth,
            "breaks": [int(truth[5]) + 1],
            "suspicious": [
                {"pair": 5, "label": "явный разрыв breaks внутри RR: разрыв отдельно"}
            ],
            "notes": "breaks задан отдельно; интервал через разрыв не строится",
        }
    )

    if fs == 125:
        cases.append(
            {
                "name": "artificial_125_deleted_peak_10",
                "x": x,
                "truth": truth,
                "proposals": np.delete(truth, 10),
                "suspicious": [
                    {
                        "pair": 9,
                        "label": "artificial(125, 30): удалён пик 10, RR 1600 мс",
                    }
                ],
                "notes": "удалён пик 10 из artificial(125, 30); соседи не изменены",
            }
        )
    return cases


def evaluate_synthetic(case: dict, fs: int) -> dict:
    sc, reasons = assess(case["x"], case["proposals"], fs, False)
    decisions = [
        decision(i, sc, reasons, THRESHOLD) for i in range(len(case["proposals"]) - 1)
    ]
    accepted = sum(d == "accept" for d in decisions)
    ix_legacy, _ = intervals(case["proposals"], case["x"][:, 0], fs)
    ix_legacy_set = set(int(i) for i in ix_legacy)
    v2_results = assess_intervals_for_mode(
        case["x"],
        case["proposals"],
        fs,
        "v2_ecg",
        V2_CONFIG,
        breaks=case.get("breaks"),
        ppg_ok=False,
    )
    by_pair = {(int(r.start), int(r.end)): r for r in v2_results}
    v2_decisions = [r.decision.label for r in v2_results]
    v2_accepted = sum(d == "accept" for d in v2_decisions)
    v2_review = sum(d == "review" for d in v2_decisions)
    v2_rejected = sum(d == "reject" for d in v2_decisions)
    for item in case["suspicious"]:
        i = item["pair"]
        start = int(case["proposals"][i])
        end = int(case["proposals"][i + 1])
        item["start"] = start
        item["end"] = end
        item["duration_s"] = (end - start) / fs
        if i in ix_legacy_set:
            item["score"] = float(min(sc[i], sc[i + 1]))
            item["decision"] = decisions[i]
        else:
            item["score"] = None
            item["decision"] = "start_or_gap"
        r = by_pair.get((start, end))
        if r is None:
            item["v2_decision"] = "break"
            item["v2_score"] = None
            item["v2_reasons"] = "gap"
            item["v2_legacy_score"] = None
            item["v2_ppg_available"] = False
            item["v2_ppg_requested"] = False
            item["v2_ppg_influenced"] = False
        else:
            item["v2_decision"] = r.decision.label
            item["v2_score"] = (
                float(r.decision.score) if r.decision.score is not None else None
            )
            item["v2_reasons"] = "|".join(r.decision.reasons)
            item["v2_legacy_score"] = r.legacy_score
            item["v2_ppg_available"] = r.ppg_available
            item["v2_ppg_requested"] = r.ppg_requested
            item["v2_ppg_influenced"] = r.ppg_influenced
    return {
        "case": case,
        "decisions": decisions,
        "accepted": accepted,
        "total": len(decisions),
        "v2_accepted": v2_accepted,
        "v2_review": v2_review,
        "v2_rejected": v2_rejected,
    }


def plot_synthetic(result: dict, fs: int, out_dir: Path) -> None:
    case = result["case"]
    x = case["x"]
    truth = case["truth"]
    proposals = case["proposals"]
    suspicious = case["suspicious"]
    t = np.arange(len(x)) / fs
    first = suspicious[0]
    center = (first["start"] + first["end"]) / 2
    half = max(2 * fs, (first["end"] - first["start"]) / 2 + fs)
    z0 = max(0, int(center - half))
    z1 = min(len(x), int(center + half))

    def _fmt_score(value):
        return f"{value:.4f}" if value is not None else "нет оценки"

    text = "\n".join(
        f"пара {s['pair']}: legacy {s['decision']} ({_fmt_score(s['score'])}); "
        f"v2_ecg {s['v2_decision']} ({_fmt_score(s['v2_score'])}, {s['v2_reasons']})"
        for s in suspicious
    )
    text += (
        f"\nвсего legacy: принято {result['accepted']}/{result['total']}; "
        f"v2: accept {result['v2_accepted']}, review {result['v2_review']}, "
        f"reject {result['v2_rejected']}"
    )

    def draw(zoom: bool) -> None:
        if zoom:
            mask = (t >= z0 / fs) & (t <= z1 / fs)
            t_plot = t[mask]
            y_plot = x[mask, 0]
            truth_plot = truth[(truth >= z0) & (truth <= z1)]
            prop_plot = proposals[(proposals >= z0) & (proposals <= z1)]
            suffix = "zoom"
            title = f"{case['name']} · {fs} Гц · крупный фрагмент"
        else:
            t_plot = t
            y_plot = x[:, 0]
            truth_plot = truth
            prop_plot = proposals
            suffix = "overview"
            title = f"{case['name']} · {fs} Гц · общий вид"
        fig, ax = plt.subplots(figsize=(13, 4.2))
        ax.plot(t_plot, y_plot, lw=0.8, color="#3d5a80", label="ЭКГ (исходная)")
        for idx, s in enumerate(suspicious):
            if s["end"] / fs >= t_plot[0] and s["start"] / fs <= t_plot[-1]:
                ax.axvspan(
                    s["start"] / fs,
                    s["end"] / fs,
                    color="crimson",
                    alpha=0.12,
                    label="сомнительный интервал" if idx == 0 else None,
                )
        if len(truth_plot):
            ax.scatter(
                truth_plot / fs,
                x[truth_plot, 0],
                marker="^",
                s=42,
                facecolors="none",
                edgecolors="green",
                label="заданные пики",
                zorder=3,
            )
        if len(prop_plot):
            ax.scatter(
                prop_plot / fs,
                x[prop_plot, 0],
                marker="o",
                s=18,
                color="crimson",
                label="пики на входе фильтра",
                zorder=4,
            )
        ax.set_xlabel("Время, с")
        ax.set_ylabel("ЭКГ, мВ")
        ax.grid(alpha=0.2)
        if case["name"] == "three_pulses_extreme_peaks":
            title = f"Пропущен средний удар · ЭКГ, {fs} Гц"
            duration_ms = round((first["end"] - first["start"]) * 1000 / fs)
            decision = {
                "review": "нужна проверка",
                "accept": "принят",
                "reject": "отклонён",
            }[first["v2_decision"]]
            caption = f"Вместо двух интервалов по 600 мс фильтр видит один в {duration_ms} мс. Решение — {decision}."
            ax.annotate(
                "Пропущенный пик",
                xy=(1, 1),
                xytext=(1.11, 0.77),
                arrowprops={"arrowstyle": "->", "color": "#394e67"},
                color="#243b55",
            )
        else:
            caption = case["notes"] + "\n" + text
        ax.set_title(title, fontsize=12, pad=34)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            fontsize=8,
            ncol=4,
            frameon=False,
        )
        ax.text(0, -0.24, caption, transform=ax.transAxes, va="top", fontsize=9)
        fig.savefig(
            out_dir / f"synthetic_{fs}_{case['name']}_{suffix}.png",
            dpi=120,
            bbox_inches="tight",
            pad_inches=0.18,
        )
        plt.close(fig)

    draw(False)
    draw(True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default="20261220-stage1",
        help="Идентификатор прогона для results/next/<run_id>/repro",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Каталог вывода (по умолчанию results/next/<run_id>/repro)",
    )
    parser.add_argument(
        "--print-table",
        action="store_true",
        help="Напечатать таблицу «вход → раньше → теперь → причина»",
    )
    args = parser.parse_args()
    global OUT
    OUT = (
        Path(args.out_dir)
        if args.out_dir
        else ROOT / "results/next" / args.run_id / "repro"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for case in LONG_CASES:
        stream = load_stream(case["segment"])
        result = reconstruct_long_case(case, stream)
        plot_long_case(result, stream, OUT)
        rr_s = (result["r1"] - result["r0"]) / case["fs"]
        old_v2_dec, old_v2_score, old_v2_reasons = old_v2_decision(
            result["v2_reasons"].split("|") if result["v2_reasons"] else [],
            result["v2_score"],
            result["v2_legacy_score"],
        )
        reason = (
            f"плоский участок {result['flat_s']:.2f} с; "
            f"причины v2_ecg: {result['v2_reasons'] or 'accept'}"
            if result["flat_s"] >= 1.0
            else f"причины v2_ecg: {result['v2_reasons'] or 'accept'}"
        )
        rows.append(
            {
                "case": case["segment"],
                "kind": "long_record",
                "method": case["method"],
                "fs": case["fs"],
                "start": case["start"],
                "end": case["end"],
                "duration_s": round(rr_s, 3),
                "score": round(result["score"], 4),
                "decision": result["decision"],
                "flat_s": round(result["flat_s"], 3),
                "second_detector_proposals": result["second_count"],
                "saved_score": result["saved_score"],
                "saved_decision": result["saved_decision"],
                "redetect_matches_saved": result["redetect_matches"],
                "old_decision": result["decision"],
                "old_score": round(result["score"], 4),
                "old_v2_decision": old_v2_dec,
                "old_v2_score": round(old_v2_score, 4),
                "old_v2_reasons": old_v2_reasons,
                "new_decision": result["v2_decision"],
                "new_score": (
                    round(result["v2_score"], 4)
                    if result["v2_score"] is not None
                    else None
                ),
                "new_reasons": result["v2_reasons"],
                "legacy_score": (
                    round(result["v2_legacy_score"], 4)
                    if result["v2_legacy_score"] is not None
                    else None
                ),
                "ppg_requested": result["v2_ppg_requested"],
                "ppg_available": result["v2_ppg_available"],
                "ppg_influenced": result["v2_ppg_influenced"],
                "v2_decision": result["v2_decision"],
                "v2_score": (
                    round(result["v2_score"], 4)
                    if result["v2_score"] is not None
                    else None
                ),
                "v2_reasons": result["v2_reasons"],
                "v2_legacy_score": (
                    round(result["v2_legacy_score"], 4)
                    if result["v2_legacy_score"] is not None
                    else None
                ),
                "v2_ppg_available": result["v2_ppg_available"],
                "v2_accepted": None,
                "v2_review": None,
                "v2_rejected": None,
                "reason": reason,
                "notes": (
                    f"RR {rr_s:.3f} с; плоский участок {result['flat_s']:.2f} с; "
                    f"предложений второго детектора: {result['second_count']}; "
                    f"v2_ecg {result['v2_decision']} ({result['v2_reasons']})"
                ),
            }
        )

    for fs in (100, 125):
        for case in build_synthetic_cases(fs):
            result = evaluate_synthetic(case, fs)
            plot_synthetic(result, fs, OUT)
            for item in case["suspicious"]:
                flat_len, _ = longest_identical_run(
                    case["x"][item["start"] : item["end"] + 1, 0]
                )
                old_score = (
                    round(item["score"], 4) if item["score"] is not None else None
                )
                new_score = (
                    round(item["v2_score"], 4) if item["v2_score"] is not None else None
                )
                legacy_score = (
                    round(item["v2_legacy_score"], 4)
                    if item["v2_legacy_score"] is not None
                    else None
                )
                old_v2_dec, old_v2_score, old_v2_reasons = old_v2_decision(
                    item["v2_reasons"].split("|") if item["v2_reasons"] else [],
                    item["v2_score"],
                    item["v2_legacy_score"],
                )
                rows.append(
                    {
                        "case": f"artificial_{fs}_{case['name']}",
                        "kind": "synthetic",
                        "method": "proposals",
                        "fs": fs,
                        "start": item["start"],
                        "end": item["end"],
                        "duration_s": round(item["duration_s"], 3),
                        "score": old_score,
                        "decision": item["decision"],
                        "flat_s": round(flat_len / fs, 3),
                        "second_detector_proposals": None,
                        "saved_score": None,
                        "saved_decision": None,
                        "redetect_matches_saved": None,
                        "old_decision": item["decision"],
                        "old_score": old_score,
                        "old_v2_decision": old_v2_dec,
                        "old_v2_score": round(old_v2_score, 4),
                        "old_v2_reasons": old_v2_reasons,
                        "new_decision": item["v2_decision"],
                        "new_score": new_score,
                        "new_reasons": item["v2_reasons"],
                        "legacy_score": legacy_score,
                        "ppg_requested": item["v2_ppg_requested"],
                        "ppg_available": item["v2_ppg_available"],
                        "ppg_influenced": item["v2_ppg_influenced"],
                        "v2_decision": item["v2_decision"],
                        "v2_score": new_score,
                        "v2_reasons": item["v2_reasons"],
                        "v2_legacy_score": legacy_score,
                        "v2_ppg_available": item["v2_ppg_available"],
                        "v2_accepted": result["v2_accepted"],
                        "v2_review": result["v2_review"],
                        "v2_rejected": result["v2_rejected"],
                        "reason": (
                            f"{item['label']}; причины v2_ecg: "
                            f"{item['v2_reasons'] or 'accept'}"
                        ),
                        "notes": (
                            f"{case['notes']}; {item['label']}; "
                            f"legacy {result['accepted']}/{result['total']}; "
                            f"v2_ecg accept {result['v2_accepted']}, "
                            f"review {result['v2_review']}, "
                            f"reject {result['v2_rejected']}"
                        ),
                    }
                )

    fields = [
        "case",
        "kind",
        "method",
        "fs",
        "start",
        "end",
        "duration_s",
        "score",
        "decision",
        "flat_s",
        "second_detector_proposals",
        "saved_score",
        "saved_decision",
        "redetect_matches_saved",
        "old_decision",
        "old_score",
        "old_v2_decision",
        "old_v2_score",
        "old_v2_reasons",
        "new_decision",
        "new_score",
        "new_reasons",
        "legacy_score",
        "ppg_requested",
        "ppg_available",
        "ppg_influenced",
        "v2_decision",
        "v2_score",
        "v2_reasons",
        "v2_legacy_score",
        "v2_ppg_available",
        "v2_accepted",
        "v2_review",
        "v2_rejected",
        "reason",
        "notes",
    ]
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"Сохранено строк: {len(rows)}; каталог: {OUT}")
    if args.print_table:
        print_control_table(rows)


CONTROL_CASES = (
    "artificial_100_three_pulses_extreme_peaks",
    "artificial_125_three_pulses_extreme_peaks",
    "artificial_100_short_segment",
    "artificial_125_short_segment",
    "artificial_100_long_rr_with_normal_neighbors",
    "artificial_125_long_rr_with_normal_neighbors",
    "artificial_100_block_edge",
    "artificial_125_block_edge",
    "artificial_100_flat_line",
    "artificial_125_flat_line",
    "artificial_125_artificial_125_deleted_peak_10",
    "3346682_0003",
    "3034224_0060",
    "x30",
)


def _fmt_decision(decision: str, score: object) -> str:
    if score in (None, "", "None"):
        return f"{decision} (нет оценки)"
    return f"{decision} ({float(score):.4f})"


def print_control_table(rows: list[dict]) -> None:
    """Напечатать таблицу «вход → раньше → теперь → причина» для отчёта."""
    print()
    print(
        "| Вход | Раньше: legacy | Раньше: v2 до исправления | Теперь: v2_ecg | Причина |"
    )
    print("|---|---|---|---|---|")
    for row in rows:
        if row["case"] not in CONTROL_CASES:
            continue
        if row["kind"] == "long_record":
            label = f"{row['case']} (RR {float(row['duration_s']):.3f} с)"
        else:
            label = (
                f"{row['case']}, пара {row['start']}–{row['end']} "
                f"(RR {float(row['duration_s']):.3f} с)"
            )
        legacy = _fmt_decision(str(row["old_decision"]), row["old_score"])
        old_v2 = _fmt_decision(str(row["old_v2_decision"]), row["old_v2_score"])
        new = _fmt_decision(str(row["new_decision"]), row["new_score"])
        if row["new_reasons"]:
            escaped_reasons = str(row["new_reasons"]).replace("|", "\\|")
            new = f"{new}; {escaped_reasons}"
        reason = str(row.get("reason", "")).replace("|", "\\|")
        print(f"| {label} | {legacy} | {old_v2} | {new} | {reason} |")


if __name__ == "__main__":
    main()
