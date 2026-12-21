"""Браковщик RR-интервалов v2: признаки на всём участке между пиками.

Поиск пиков и решение по интервалам разделены: исходные пики не меняются,
для каждого RR возвращается отдельный результат с признаками, причинами,
решением accept/reject/review и исходным баллом legacy. Эталон, категория
источника, ID сценария и маска помехи в браковщик не передаются.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .decision import (
    HARD_REASONS as HARD_REASONS,
)
from .decision import (
    REVIEW_REASONS as REVIEW_REASONS,
)
from .decision import (
    decide_from_features,
)
from .ppg import analyze_ppg, ppg_interval
from .rejection import assess as legacy_assess
from .signal_processing import filtered
from .structures import IntervalFeatures, IntervalResult

DEFAULTS: dict[str, Any] = {
    "accept_threshold": 0.65,
    "reject_threshold": 0.35,
    "flat_min_s": 0.5,
    "flat_min_fraction": 0.2,
    "near_constant_window_s": 0.2,
    "near_constant_rel": 0.05,
    "near_constant_min_s": 1.0,
    "low_variability_window_s": 0.5,
    "low_variability_rel": 0.02,
    "low_variability_min_s": 1.0,
    "saturation_fraction": 0.2,
    "saturation_min_s": 0.3,
    "neighbor_k": 5,
    "min_neighbors": 2,
    "near_double_low": 1.6,
    "near_double_high": 2.4,
    "short_rr_ratio": 0.75,
    "short_pair_tolerance": 0.25,
    "long_rr_min_s": 1.5,
    "candidate_band": [5.0, 25.0],
    "candidate_prominence_rel": 0.25,
    "candidate_min_distance_s": 0.25,
    "candidate_min_score": 0.5,
    "candidate_shape_min": 0.5,
    "candidate_match_tol_s": 0.1,
    "extra_peak_shape_threshold": 0.65,
    "extra_peak_short_ratio": 0.75,
    "ppg_band": [0.5, 6.0],
    "ppg_min_prominence_rel": 0.45,
    "ppg_min_distance_s": 0.3,
    "ppg_delay_min_s": -0.4,
    "ppg_delay_max_s": 0.6,
    "ppg_delay_tolerance_s": 0.15,
    "ppg_min_beats": 3,
    "ppg_min_assigned_fraction": 0.6,
    "ppg_min_delay_consistency": 0.8,
    "ppg_max_delay_mad_s": 0.06,
    "legacy_radius_s": 0.12,
    "edge_margin_s": 0.12,
}


def rejection_params(config: dict[str, Any] | None) -> dict[str, Any]:
    """Параметры rejection_v2 из конфигурации с разумными значениями по умолчанию."""
    params = dict(DEFAULTS)
    if not config:
        return params
    if "threshold" in config:
        params["accept_threshold"] = float(config["threshold"])
    section = config.get("rejection_v2")
    if isinstance(section, dict):
        params.update(section)
    elif any(key in config for key in DEFAULTS):
        params.update({key: value for key, value in config.items() if key in DEFAULTS})
    return params


def _as_2d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        return arr[:, None]
    return arr


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """Длина и начало самой длинной серии True."""
    if len(mask) == 0:
        return 0, 0
    padded = np.r_[False, mask.astype(bool), False]
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    if len(starts) == 0:
        return 0, 0
    lengths = ends - starts
    k = int(lengths.argmax())
    return int(lengths[k]), int(starts[k])


def _longest_equal_run(y: np.ndarray) -> tuple[int, int]:
    """Длина и начало самой длинной серии одинаковых подряд отсчётов."""
    if len(y) == 0:
        return 0, 0
    change = np.r_[True, y[1:] != y[:-1]]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, len(y)])
    k = int(lengths.argmax())
    return int(lengths[k]), int(starts[k])


def _robust_scale(z: np.ndarray) -> float:
    """Устойчивый масштаб: межпроцентильный размах p90-p10, при нуле — MAD/std."""
    finite = z[np.isfinite(z)]
    if len(finite) < 2:
        return 0.0
    p10, p90 = np.percentile(finite, [10, 90])
    span = float(p90 - p10)
    if span > 0:
        return span
    med = float(np.median(finite))
    mad = float(1.4826 * np.median(np.abs(finite - med)))
    if mad > 0:
        return mad
    std = float(np.std(finite))
    return std if std > 0 else 0.0


def _sliding_covered(
    y: np.ndarray,
    win: int,
    values: np.ndarray,
    threshold: float,
    fs: int,
) -> tuple[float, int, int]:
    """Длительность и границы покрытия окнами, где значение <= порога."""
    if len(y) < win or win <= 0:
        return 0.0, 0, 0
    mask = values <= threshold
    length, start = _longest_true_run(mask)
    if length == 0:
        return 0.0, 0, 0
    covered = length + win - 1
    return covered / fs, start, start + covered - 1


def _signal_features(
    y: np.ndarray,
    fs: int,
    scale: float,
    rails: tuple[float, float],
    p: dict,
) -> dict[str, Any]:
    n = len(y)
    eq_len, eq_start = _longest_equal_run(y)
    longest_equal_s = eq_len / fs
    longest_equal_fraction = eq_len / n if n else 0.0

    win_nc = max(1, int(round(float(p["near_constant_window_s"]) * fs)))
    if n >= win_nc:
        sw = sliding_window_view(y, win_nc)
        ranges = sw.max(axis=1) - sw.min(axis=1)
        nc_s, nc_start, nc_end = _sliding_covered(
            y, win_nc, ranges, float(p["near_constant_rel"]) * scale, fs
        )
    else:
        nc_s, nc_start, nc_end = 0.0, 0, 0

    win_lv = max(1, int(round(float(p["low_variability_window_s"]) * fs)))
    if n >= win_lv:
        sw = sliding_window_view(y, win_lv)
        stds = sw.std(axis=1)
        lv_s, lv_start, lv_end = _sliding_covered(
            y, win_lv, stds, float(p["low_variability_rel"]) * scale, fs
        )
    else:
        lv_s, lv_start, lv_end = 0.0, 0, 0

    lo, hi = rails
    at_rail = (y == lo) | (y == hi)
    sat_fraction = float(at_rail.mean()) if n else 0.0
    sat_len, sat_start = _longest_true_run(at_rail)
    sat_s = sat_len / fs
    sat_end = sat_start + sat_len - 1 if sat_len else 0

    return {
        "longest_equal_s": float(longest_equal_s),
        "longest_equal_fraction": float(longest_equal_fraction),
        "flat_start": int(eq_start),
        "flat_end": int(eq_start + eq_len - 1) if eq_len else 0,
        "longest_near_constant_s": float(nc_s),
        "near_constant_start": int(nc_start),
        "near_constant_end": int(nc_end),
        "low_variability_s": float(lv_s),
        "low_variability_start": int(lv_start),
        "low_variability_end": int(lv_end),
        "saturation_fraction": float(sat_fraction),
        "saturation_duration_s": float(sat_s),
        "saturation_start": int(sat_start),
        "saturation_end": int(sat_end),
    }


def _hard_signal_reasons(f: dict[str, Any], p: dict, duration_s: float) -> list[str]:
    reasons: list[str] = []
    flat_s = f["longest_equal_s"]
    nc_s = f["longest_near_constant_s"]
    lv_s = f["low_variability_s"]
    sat_s = f["saturation_duration_s"]
    whole = 0.9 * duration_s
    if (flat_s >= float(p["flat_min_s"]) or (flat_s >= whole and flat_s >= 0.3)) and f[
        "longest_equal_fraction"
    ] >= float(p["flat_min_fraction"]):
        reasons.append("flat")
    if (
        nc_s >= float(p["near_constant_min_s"]) or (nc_s >= whole and nc_s >= 0.5)
    ) and (
        lv_s >= float(p["low_variability_min_s"]) or (lv_s >= whole and lv_s >= 0.5)
    ):
        reasons.append("near_constant")
    if lv_s >= float(p["low_variability_min_s"]) or (lv_s >= whole and lv_s >= 0.5):
        reasons.append("low_variability")
    if f["saturation_fraction"] > float(p["saturation_fraction"]) and (
        sat_s >= float(p["saturation_min_s"]) or (sat_s >= whole and sat_s >= 0.2)
    ):
        reasons.append("saturation")
    return reasons


def _break_positions(breaks: np.ndarray | list[int] | None, n: int) -> np.ndarray:
    if breaks is None:
        return np.array([], dtype=int)
    arr = np.asarray(breaks)
    if arr.dtype == bool:
        if len(arr) != n:
            raise ValueError("breaks-маска должна совпадать по длине с сигналом")
        return np.flatnonzero(arr)
    return np.sort(np.asarray(arr, dtype=int))


def _crosses_break(start: int, end: int, breaks: np.ndarray) -> bool:
    if len(breaks) == 0:
        return False
    pos = int(np.searchsorted(breaks, start, side="right"))
    return bool(pos < len(breaks) and breaks[pos] <= end)


def _beat_template(
    z: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    p: dict,
    legacy_sc: np.ndarray,
    legacy_reasons: np.ndarray,
) -> np.ndarray | None:
    r = int(round(float(p["legacy_radius_s"]) * fs))
    beats: list[np.ndarray] = []
    fallback: list[np.ndarray] = []
    for j, pk in enumerate(peaks):
        pk = int(pk)
        if pk - r < 0 or pk + r >= len(z):
            continue
        beat = z[pk - r : pk + r]
        if not np.isfinite(beat).all():
            continue
        centered = beat - beat.mean()
        fallback.append(centered)
        if legacy_reasons[j] in ("incomplete", "too_few_beats"):
            continue
        if legacy_sc[j] < 0.5:
            continue
        beats.append(centered)
    use = beats if len(beats) >= 2 else fallback
    if not use:
        return None
    return np.median(np.stack(use), axis=0)


def _internal_candidates(
    x: np.ndarray,
    start: int,
    end: int,
    fs: int,
    p: dict,
    ecg_f: np.ndarray,
    template: np.ndarray | None,
    other_peaks: np.ndarray | None,
    ppg_info: dict[str, Any],
    expected_delay: float | None,
    scale: float,
) -> list[dict[str, Any]]:
    if scale <= 0 or end - start < 2:
        return []
    z = ecg_f[start : end + 1]
    if not np.isfinite(z).all():
        return []
    k = max(1, int(round(0.04 * fs)))
    env = np.abs(z)
    if k > 1 and len(env) >= k:
        env = np.convolve(env, np.ones(k) / k, mode="same")
    prom = float(p["candidate_prominence_rel"]) * scale
    if prom <= 0:
        return []
    dist = max(1, int(round(float(p["candidate_min_distance_s"]) * fs)))
    idx, props = signal.find_peaks(env, distance=dist, prominence=prom)
    if len(idx) == 0:
        return []
    margin = int(round(float(p["candidate_min_distance_s"]) * fs))
    r = int(round(float(p["legacy_radius_s"]) * fs))
    tol = float(p["candidate_match_tol_s"]) * fs
    op = (
        np.sort(np.asarray(other_peaks, dtype=int))
        if other_peaks is not None and len(other_peaks)
        else None
    )
    free_pulses: set[int] = set()
    if ppg_info["available"] and expected_delay is not None:
        # Один импульс может поддерживать только один комплекс, в том числе
        # среди внутренних кандидатов. Учитываем задержку относительно ЭКГ.
        delay = round(expected_delay * fs)
        free_pulses = {
            int(pulse)
            for pulse in ppg_info["pulses"]
            if start < pulse - delay < end and pulse not in ppg_info["used"]
        }
    out: list[dict[str, Any]] = []
    for n, pos in enumerate(idx):
        c = start + int(pos)
        if c <= start + margin or c >= end - margin:
            continue
        prominence = float(props["prominences"][n])
        energy_score = min(1.0, prominence / (2.0 * prom))
        shape_score = 0.0
        if template is not None and c - r >= 0 and c + r < len(x):
            beat = x[c - r : c + r, 0]
            if np.isfinite(beat).all():
                beat = beat - beat.mean()
                denom = float(np.linalg.norm(beat) * np.linalg.norm(template)) + 1e-12
                shape_score = float(np.clip(beat @ template / denom, 0.0, 1.0))
        second_support = False
        if op is not None and len(op):
            pos = int(np.searchsorted(op, c - tol, side="left"))
            second_support = bool(pos < len(op) and op[pos] <= c + tol)
        ppg_support = False
        if free_pulses and expected_delay is not None:
            target = c + expected_delay * fs
            pulse = min(free_pulses, key=lambda v: (abs(v - target), v))
            if abs(pulse - target) <= float(p["ppg_delay_tolerance_s"]) * fs:
                free_pulses.remove(pulse)
                ppg_support = True
        base = min(shape_score, energy_score)
        if second_support and energy_score >= 0.5:
            base = max(base, 0.75)
        if ppg_support and energy_score >= 0.5:
            base = max(base, 0.75)
        strong = bool(
            base >= float(p["candidate_min_score"])
            and (
                shape_score >= float(p["candidate_shape_min"])
                or second_support
                or ppg_support
            )
        )
        out.append(
            {
                "sample": c,
                "score": float(base),
                "shape": float(shape_score),
                "energy": float(energy_score),
                "second": second_support,
                "ppg": ppg_support,
                "strong": strong,
            }
        )
    return out


def _is_extra_peak(
    j: int,
    peaks: np.ndarray,
    durations: dict[int, float],
    valid_set: set[int],
    local_median: float | None,
    p: dict,
    legacy_sc: np.ndarray,
    legacy_reasons: np.ndarray,
) -> tuple[bool, float | None]:
    if j <= 0 or j >= len(peaks) - 1:
        return False, None
    if j - 1 not in valid_set or j not in valid_set:
        return False, None
    if legacy_reasons[j] in ("incomplete", "too_few_beats"):
        return False, None
    shape = float(legacy_sc[j])
    if shape >= float(p["extra_peak_shape_threshold"]):
        return False, None
    if local_median is None or local_median <= 0:
        return False, None
    short_thr = float(p["extra_peak_short_ratio"]) * local_median
    if durations[j - 1] < short_thr and durations[j] < short_thr:
        return True, shape
    return False, None


def _dedupe(items: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class _CoreInterval:
    """Признаки и балл интервала до применения порога accept."""

    start: int
    end: int
    duration_s: float
    features: IntervalFeatures
    legacy_score: float | None
    reasons: tuple[str, ...]
    score: float | None
    ppg_requested: bool
    ppg_available: bool
    version: str = "v2"


def _assess_core(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any] | None = None,
    *,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
    ppg_ok: bool = False,
    ppg_requested: bool | None = None,
) -> tuple[list[_CoreInterval], dict[str, Any]]:
    """Посчитать признаки и баллы один раз, без выбора порога accept."""
    p = rejection_params(config)
    x2 = _as_2d(x)
    n = len(x2)
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) < 2 or n == 0:
        return [], p
    break_positions = _break_positions(breaks, n)
    legacy_sc, legacy_reasons = legacy_assess(x2, peaks, fs, False)
    band = [
        float(p["candidate_band"][0]),
        min(float(p["candidate_band"][1]), fs * 0.45),
    ]
    ecg_f = filtered(x2[:, 0], fs, band) if band[1] > band[0] else np.full(n, np.nan)
    template = _beat_template(x2[:, 0], peaks, fs, p, legacy_sc, legacy_reasons)
    requested = bool(ppg_ok) if ppg_requested is None else bool(ppg_requested)
    ppg_info = analyze_ppg(x2, peaks, fs, p, ppg_ok, requested=requested)

    finite_z = x2[:, 0][np.isfinite(x2[:, 0])]
    rails = (
        (float(finite_z.min()), float(finite_z.max())) if len(finite_z) else (0.0, 0.0)
    )

    valid: list[int] = []
    for i in range(len(peaks) - 1):
        s, e = int(peaks[i]), int(peaks[i + 1])
        if s < 0 or e >= n or e <= s:
            continue
        if not np.isfinite(x2[s : e + 1, 0]).all():
            continue
        if _crosses_break(s, e, break_positions):
            continue
        valid.append(i)
    if not valid:
        return [], p
    valid_set = set(valid)
    op_sorted = (
        np.sort(np.asarray(other_peaks, dtype=int))
        if other_peaks is not None and len(other_peaks)
        else None
    )
    disagreement_tol = int(round(float(p["candidate_match_tol_s"]) * fs))

    runs: list[tuple[int, int]] = []
    run_start = valid[0]
    prev = valid[0]
    for i in valid[1:]:
        if i != prev + 1:
            runs.append((run_start, prev))
            run_start = i
        prev = i
    runs.append((run_start, prev))
    run_of: dict[int, tuple[int, int]] = {}
    for a, b in runs:
        for i in range(a, b + 1):
            run_of[i] = (a, b)

    durations = {i: (int(peaks[i + 1]) - int(peaks[i])) / fs for i in valid}
    sig_feats: dict[int, dict[str, Any]] = {}
    scales: dict[int, float] = {}
    hard_signal: dict[int, bool] = {}
    hard_reasons: dict[int, list[str]] = {}
    scale = _robust_scale(x2[:, 0])
    for i in valid:
        s, e = int(peaks[i]), int(peaks[i + 1])
        scales[i] = scale
        f = _signal_features(x2[s : e + 1, 0], fs, scale, rails, p)
        sig_feats[i] = f
        hard_list = _hard_signal_reasons(f, p, durations[i])
        hard_reasons[i] = hard_list
        hard_signal[i] = bool(hard_list)

    global_median = float(np.median([durations[i] for i in valid])) if valid else None
    k_neighbors = int(p["neighbor_k"])
    min_neighbors = int(p["min_neighbors"])
    core: list[_CoreInterval] = []

    for i in valid:
        s, e = int(peaks[i]), int(peaks[i + 1])
        dur = durations[i]
        run_a, run_b = run_of[i]
        neighbors = [
            j
            for j in range(max(run_a, i - k_neighbors), min(run_b, i + k_neighbors) + 1)
            if j != i and j in valid_set and not hard_signal[j]
        ]
        neighbor_count = len(neighbors)
        if neighbor_count:
            nd = np.array([durations[j] for j in neighbors], dtype=float)
            local_median = float(np.median(nd))
            local_mad = float(1.4826 * np.median(np.abs(nd - local_median)))
        else:
            local_median = None
            local_mad = None
        neighbor_deficit = neighbor_count < min_neighbors
        ratio = (
            dur / local_median
            if local_median is not None and local_median > 0
            else None
        )
        near_double = bool(
            ratio is not None
            and not neighbor_deficit
            and float(p["near_double_low"]) <= ratio <= float(p["near_double_high"])
        )
        long_rr = bool(
            dur >= float(p["long_rr_min_s"])
            or (
                global_median is not None
                and global_median > 0
                and dur > 1.5 * global_median
            )
        )
        short_pair_sum: float | None = None
        if (
            ratio is not None
            and ratio >= float(p["near_double_low"])
            and local_median is not None
            and local_median > 0
        ):
            short_thr = float(p["short_rr_ratio"]) * local_median
            tol = float(p["short_pair_tolerance"]) * max(local_median, dur)
            for j in range(run_a, run_b):
                if j in (i, i - 1) or j not in valid_set or j + 1 not in valid_set:
                    continue
                if durations[j] < short_thr and durations[j + 1] < short_thr:
                    total = durations[j] + durations[j + 1]
                    if abs(total - dur) <= tol:
                        short_pair_sum = float(total)
                        break
        detector_disagreement = False
        if op_sorted is not None:
            pos = int(np.searchsorted(op_sorted, s + disagreement_tol, side="right"))
            detector_disagreement = bool(
                pos < len(op_sorted) and op_sorted[pos] < e - disagreement_tol
            )

        suspicious = bool(
            near_double
            or detector_disagreement
            or short_pair_sum is not None
            or long_rr
            or (
                local_median is not None
                and local_median > 0
                and dur > 1.5 * local_median
            )
        )
        ppg_available, ppg_consistent, expected_delay, ppg_missed_raw = ppg_interval(
            peaks, i, fs, p, ppg_info, hard_signal, valid_set, run_a, run_b
        )
        ppg_missed = bool(ppg_missed_raw and suspicious)
        candidates: list[dict[str, Any]] = []
        if suspicious:
            candidates = _internal_candidates(
                x2,
                s,
                e,
                fs,
                p,
                ecg_f,
                template,
                other_peaks,
                ppg_info,
                expected_delay if ppg_available else None,
                scales[i],
            )
        strong_candidates = [c for c in candidates if c["strong"]]
        weak_candidates = [c for c in candidates if not c["strong"]]
        best_candidate = (
            max(candidates, key=lambda c: c["score"]) if candidates else None
        )

        extra_flag = False
        extra_score: float | None = None
        extra_sample: int | None = None
        for j in (i, i + 1):
            flag, shape = _is_extra_peak(
                j,
                peaks,
                durations,
                valid_set,
                local_median,
                p,
                legacy_sc,
                legacy_reasons,
            )
            if flag:
                extra_flag = True
                extra_score = shape
                extra_sample = int(peaks[j])
                break

        edge_margin = int(round(float(p["edge_margin_s"]) * fs))
        edge_peak = bool(s < edge_margin or e > n - 1 - edge_margin)

        if legacy_reasons[i] in ("incomplete", "too_few_beats") or legacy_reasons[
            i + 1
        ] in ("incomplete", "too_few_beats"):
            legacy_score: float | None = None
        else:
            legacy_score = float(min(legacy_sc[i], legacy_sc[i + 1]))

        reasons: list[str] = list(hard_reasons[i])
        if near_double:
            reasons.append("near_double_rr")
        if detector_disagreement:
            reasons.append("detector_disagreement")
        if neighbor_deficit and long_rr:
            reasons.append("neighbor_deficit")
        if short_pair_sum is not None:
            reasons.append("short_pair_sum")
        if strong_candidates:
            reasons.append("internal_candidate")
        elif weak_candidates:
            reasons.append("weak_internal_candidate")
        if extra_flag:
            reasons.append("extra_peak")
        if ppg_available:
            if ppg_consistent is False:
                reasons.append("ppg_inconsistent")
            if ppg_missed and not strong_candidates:
                reasons.append("ppg_missed_pulse")
        if edge_peak:
            reasons.append("edge_peak")
        if legacy_score is not None and legacy_score < float(p["reject_threshold"]):
            reasons.append("low_shape_score")

        signal_score = 0.0 if hard_reasons[i] else 1.0
        rhythm_score = 1.0
        if (
            near_double
            or detector_disagreement
            or short_pair_sum is not None
            or (neighbor_deficit and long_rr)
        ):
            rhythm_score = 0.5
        candidate_score = (
            0.0 if strong_candidates else (0.5 if weak_candidates else 1.0)
        )
        extra_component = 0.0 if extra_flag else 1.0
        ppg_score = 1.0
        if ppg_available and ppg_consistent is False:
            ppg_score = 0.5
        if ppg_available and ppg_missed and not strong_candidates:
            ppg_score = min(ppg_score, 0.5)
        edge_score = 0.5 if edge_peak else 1.0
        if legacy_score is None:
            # Нет оценки формы: не подменяем её максимальной уверенностью.
            score: float | None = None
        else:
            score = float(
                np.clip(
                    min(
                        signal_score,
                        rhythm_score,
                        candidate_score,
                        extra_component,
                        ppg_score,
                        legacy_score,
                        edge_score,
                    ),
                    0.0,
                    1.0,
                )
            )
        ppg_alert = bool(
            ppg_available
            and (ppg_consistent is False or (ppg_missed and not strong_candidates))
        )

        features = IntervalFeatures(
            start=s,
            end=e,
            duration_s=float(dur),
            longest_equal_s=sig_feats[i]["longest_equal_s"],
            longest_equal_fraction=sig_feats[i]["longest_equal_fraction"],
            longest_near_constant_s=sig_feats[i]["longest_near_constant_s"],
            low_variability_s=sig_feats[i]["low_variability_s"],
            saturation_fraction=sig_feats[i]["saturation_fraction"],
            local_median_rr_s=local_median,
            local_mad_rr_s=local_mad,
            neighbor_count=neighbor_count,
            rr_ratio_to_median=ratio,
            near_double_rr=near_double,
            short_pair_sum_s=short_pair_sum,
            detector_disagreement=detector_disagreement,
            internal_candidates=len(strong_candidates),
            extra_peak_score=extra_score,
            ppg_requested=requested,
            ppg_available=ppg_available,
            ppg_consistent=ppg_consistent,
            extra={
                "flat_start": (
                    s + sig_feats[i]["flat_start"]
                    if sig_feats[i]["longest_equal_s"] > 0
                    else None
                ),
                "flat_end": (
                    s + sig_feats[i]["flat_end"]
                    if sig_feats[i]["longest_equal_s"] > 0
                    else None
                ),
                "near_constant_start": (
                    s + sig_feats[i]["near_constant_start"]
                    if sig_feats[i]["longest_near_constant_s"] > 0
                    else None
                ),
                "near_constant_end": (
                    s + sig_feats[i]["near_constant_end"]
                    if sig_feats[i]["longest_near_constant_s"] > 0
                    else None
                ),
                "low_variability_start": (
                    s + sig_feats[i]["low_variability_start"]
                    if sig_feats[i]["low_variability_s"] > 0
                    else None
                ),
                "low_variability_end": (
                    s + sig_feats[i]["low_variability_end"]
                    if sig_feats[i]["low_variability_s"] > 0
                    else None
                ),
                "saturation_duration_s": sig_feats[i]["saturation_duration_s"],
                "saturation_start": (
                    s + sig_feats[i]["saturation_start"]
                    if sig_feats[i]["saturation_duration_s"] > 0
                    else None
                ),
                "saturation_end": (
                    s + sig_feats[i]["saturation_end"]
                    if sig_feats[i]["saturation_duration_s"] > 0
                    else None
                ),
                "neighbor_deficit": neighbor_deficit,
                "long_rr": long_rr,
                "internal_candidate_score": (
                    float(best_candidate["score"]) if best_candidate else None
                ),
                "internal_candidate_sample": (
                    int(best_candidate["sample"]) if best_candidate else None
                ),
                "weak_internal_candidates": len(weak_candidates),
                "extra_peak": extra_flag,
                "extra_peak_sample": extra_sample,
                "edge_peak": edge_peak,
                "ppg_requested": requested,
                "ppg_alert": ppg_alert,
                "ppg_delay_s": expected_delay,
                "ppg_missed_pulse": ppg_missed,
                "ppg_assigned_fraction": float(ppg_info["assigned_fraction"]),
                "ppg_delay_consistency": float(ppg_info["delay_consistency"]),
                "ppg_delay_mad_s": ppg_info["delay_mad_s"],
                "ppg_sign": int(ppg_info["sign"]),
                "ppg_reason": str(ppg_info["reason"]),
                "legacy_reasons": "|".join(
                    [str(legacy_reasons[i]), str(legacy_reasons[i + 1])]
                ),
                "scale": float(scales[i]),
            },
        )
        core.append(
            _CoreInterval(
                start=s,
                end=e,
                duration_s=float(dur),
                features=features,
                legacy_score=legacy_score,
                reasons=_dedupe(reasons),
                score=score,
                ppg_requested=requested,
                ppg_available=ppg_available,
                version="v2",
            )
        )
    return core, p


def _build_results(
    core: list[_CoreInterval],
    params: dict[str, Any],
    version: str = "v2",
    *,
    ecg_core: list[_CoreInterval] | None = None,
) -> list[IntervalResult]:
    """Применить единую функцию решения к уже посчитанным признакам."""
    results: list[IntervalResult] = []
    for index, item in enumerate(core):
        decision = decide_from_features(
            item.reasons,
            item.score,
            params,
            ppg_requested=item.ppg_requested,
            ppg_available=item.ppg_available,
            version=version,
        )
        influenced = False
        features = item.features
        if ecg_core is not None:
            ecg = ecg_core[index]
            if (item.start, item.end) != (ecg.start, ecg.end):
                raise ValueError("Разные RR при сравнении с PPG и без неё")
            baseline = decide_from_features(ecg.reasons, ecg.score, params)
            influenced = baseline.label != decision.label
            if influenced and not item.ppg_available:
                raise ValueError("Без локальной PPG решение должно совпадать с ЭКГ")
            if influenced:
                decision = replace(decision, ppg_influenced=True)
                features = replace(features, ppg_influenced=True)
        results.append(
            IntervalResult(
                start=item.start,
                end=item.end,
                duration_s=item.duration_s,
                decision=decision,
                features=features,
                legacy_score=item.legacy_score,
                version=version,
                ppg_requested=item.ppg_requested,
                ppg_available=item.ppg_available,
                ppg_influenced=influenced,
            )
        )
    return results


def assess_intervals_with_flags(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any] | None = None,
    *,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
    ppg_ok: bool = False,
    ppg_requested: bool | None = None,
) -> list[IntervalResult]:
    """Проверить RR с явными флагами запроса и доступности PPG."""
    core, p = _assess_core(
        x,
        peaks,
        fs,
        config,
        other_peaks=other_peaks,
        breaks=breaks,
        ppg_ok=ppg_ok,
        ppg_requested=ppg_requested,
    )
    # Флаг относится к конкретному порогу. Для сравнения пики не ищем заново.
    ecg_core = None
    if any(item.ppg_available for item in core):
        ecg_core, _ = _assess_core(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=False,
            ppg_requested=False,
        )
    return _build_results(core, p, ecg_core=ecg_core)


def assess_intervals(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any] | None = None,
    *,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
    ppg_ok: bool = False,
) -> list[IntervalResult]:
    """Проверить все RR-интервалы между соседними пиками.

    Возвращает результаты только для интервалов, не пересекающих разрыв,
    NaN или смену отведения. Исходные пики не изменяются.
    """
    return assess_intervals_with_flags(
        x,
        peaks,
        fs,
        config,
        other_peaks=other_peaks,
        breaks=breaks,
        ppg_ok=ppg_ok,
        ppg_requested=ppg_ok,
    )


def assess_intervals_multi(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    config: dict[str, Any] | None = None,
    thresholds: Iterable[float] | None = None,
    *,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
    ppg_ok: bool = False,
) -> dict[float, list[IntervalResult]]:
    """Пересчитать решения на нескольких порогах accept из одних признаков.

    Пики и признаки считаются один раз; меняется только ``accept_threshold``.
    """
    core, p = _assess_core(
        x,
        peaks,
        fs,
        config,
        other_peaks=other_peaks,
        breaks=breaks,
        ppg_ok=ppg_ok,
        ppg_requested=ppg_ok,
    )
    # Флаг относится к конкретному порогу. Для сравнения пики не ищем заново.
    ecg_core = None
    if any(item.ppg_available for item in core):
        ecg_core, _ = _assess_core(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=False,
            ppg_requested=False,
        )
    if thresholds is None:
        thresholds = [float(p["accept_threshold"])]
    out: dict[float, list[IntervalResult]] = {}
    for threshold in thresholds:
        t = float(threshold)
        params_t = dict(p)
        params_t["accept_threshold"] = t
        out[t] = _build_results(core, params_t, ecg_core=ecg_core)
    return out
