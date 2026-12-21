"""Анализ пульсовой волны (PPG) для браковщика RR-интервалов v2.

Пульсовая волна используется только как дополнительная проверка: при
ненадёжной или отсутствующей PPG браковщик возвращается к режиму ЭКГ
(``ppg_available=False``) без штрафа. Надёжность оценивается глобально по
доле назначенных импульсов, стабильности задержки и назначению 1:1 без
повторного использования одного импульса. Полярность импульсов выбирается
автоматически (положительные или отрицательные экстремумы отфильтрованной
PPG), чтобы не зависеть от инверсии канала.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from .quality import quality
from .signal_processing import filtered


def ppg_quality_ok(x: np.ndarray, fs: int, config: dict[str, Any]) -> bool:
    """Пригодность канала PPG по оценке качества окна (категория clean)."""
    arr = np.asarray(x)
    if arr.ndim < 2 or arr.shape[1] < 2:
        return False
    return bool(quality(arr[:, 1], fs, 1, config)["category"] == "clean")


def pulse_assignment_unique(info: dict[str, Any]) -> bool:
    """Инвариант: один импульс PPG назначен не более чем одному пику ЭКГ."""
    assigned = np.asarray(info.get("assigned", []), dtype=int)
    used = assigned[assigned >= 0]
    return len(used) == len(set(used.tolist()))


def _pulse_peaks(y: np.ndarray, fs: int, p: dict[str, Any], sign: int) -> np.ndarray:
    z = y * sign
    distance = max(1, int(round(float(p["ppg_min_distance_s"]) * fs)))
    prominence = float(p["ppg_min_prominence_rel"]) * float(np.std(z))
    if prominence <= 0:
        return np.array([], dtype=int)
    return signal.find_peaks(z, distance=distance, prominence=prominence)[0]


def _assign_pulses(
    peaks: np.ndarray,
    pulses: np.ndarray,
    fs: int,
    p: dict[str, Any],
    sign: int,
) -> dict[str, Any]:
    """Назначить импульсы PPG пикам ЭКГ 1:1 с учётом задержки.

    Сначала оценивается типичная задержка по однозначным пикам (ровно один
    импульс в окне поиска), затем все пары «пик — импульс» в пределах допуска
    сортируются по близости к задержке и назначаются жадно: каждый пик
    получает не более одного импульса, каждый импульс используется не более
    одного раза.
    """
    dmin = int(round(float(p["ppg_delay_min_s"]) * fs))
    dmax = int(round(float(p["ppg_delay_max_s"]) * fs))
    tol = float(p["ppg_delay_tolerance_s"])
    min_beats = int(p["ppg_min_beats"])
    candidates: list[np.ndarray] = []
    first_delays: list[float] = []
    unambiguous: list[float] = []
    for pk in peaks:
        cand = pulses[(pulses >= pk + dmin) & (pulses <= pk + dmax)]
        candidates.append(cand)
        if len(cand):
            delay = float((cand[0] - pk) / fs)
            first_delays.append(delay)
            if len(cand) == 1:
                unambiguous.append(delay)
    if len(unambiguous) >= min_beats:
        initial_delay = float(np.median(unambiguous))
    elif len(first_delays) >= min_beats:
        initial_delay = float(np.median(first_delays))
    else:
        return {
            "available": False,
            "pulses": pulses,
            "assigned": np.full(len(peaks), -1, dtype=int),
            "delays": np.full(len(peaks), np.nan),
            "median_delay": None,
            "used": set(),
            "candidates": candidates,
            "sign": sign,
            "assigned_fraction": 0.0,
            "delay_consistency": 0.0,
            "delay_mad_s": None,
            "n_assigned": 0,
            "n_peaks": int(len(peaks)),
            "n_pulses": int(len(pulses)),
            "initial_delay_s": None,
            "reason": "few_delays",
        }
    pairs: list[tuple[float, int, int, float]] = []
    for j, pk in enumerate(peaks):
        for pulse in candidates[j]:
            delay = float((pulse - pk) / fs)
            if abs(delay - initial_delay) <= tol:
                pairs.append((abs(delay - initial_delay), j, int(pulse), delay))
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    assigned = np.full(len(peaks), -1, dtype=int)
    delays = np.full(len(peaks), np.nan)
    used: set[int] = set()
    for _, j, pulse, delay in pairs:
        if assigned[j] >= 0 or pulse in used:
            continue
        assigned[j] = pulse
        delays[j] = delay
        used.add(pulse)
    n_assigned = int((assigned >= 0).sum())
    assigned_fraction = n_assigned / len(peaks) if len(peaks) else 0.0
    valid_delays = delays[np.isfinite(delays)]
    if len(valid_delays) < min_beats:
        return {
            "available": False,
            "pulses": pulses,
            "assigned": assigned,
            "delays": delays,
            "median_delay": None,
            "used": used,
            "candidates": candidates,
            "sign": sign,
            "assigned_fraction": float(assigned_fraction),
            "delay_consistency": 0.0,
            "delay_mad_s": None,
            "n_assigned": n_assigned,
            "n_peaks": int(len(peaks)),
            "n_pulses": int(len(pulses)),
            "initial_delay_s": float(initial_delay),
            "reason": "few_assigned",
        }
    median_delay = float(np.median(valid_delays))
    consistency = float(np.mean(np.abs(valid_delays - median_delay) <= tol))
    mad = float(1.4826 * np.median(np.abs(valid_delays - median_delay)))
    reliable = bool(
        assigned_fraction >= float(p["ppg_min_assigned_fraction"])
        and consistency >= float(p["ppg_min_delay_consistency"])
        and mad <= float(p["ppg_max_delay_mad_s"])
    )
    return {
        "available": reliable,
        "pulses": pulses,
        "assigned": assigned,
        "delays": delays,
        "median_delay": median_delay,
        "used": used,
        "candidates": candidates,
        "sign": sign,
        "assigned_fraction": float(assigned_fraction),
        "delay_consistency": consistency,
        "delay_mad_s": mad,
        "n_assigned": n_assigned,
        "n_peaks": int(len(peaks)),
        "n_pulses": int(len(pulses)),
        "initial_delay_s": float(initial_delay),
        "reason": "ok" if reliable else "unreliable",
    }


def _empty_info(
    reason: str, n_peaks: int, *, requested: bool = False
) -> dict[str, Any]:
    return {
        "available": False,
        "requested": bool(requested),
        "pulses": np.array([], dtype=int),
        "assigned": np.full(n_peaks, -1, dtype=int),
        "delays": np.full(n_peaks, np.nan),
        "median_delay": None,
        "used": set(),
        "candidates": [np.array([], dtype=int) for _ in range(n_peaks)],
        "sign": 0,
        "assigned_fraction": 0.0,
        "delay_consistency": 0.0,
        "delay_mad_s": None,
        "n_assigned": 0,
        "n_peaks": n_peaks,
        "n_pulses": 0,
        "initial_delay_s": None,
        "reason": reason,
    }


def analyze_ppg(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    p: dict[str, Any],
    ppg_ok: bool,
    requested: bool | None = None,
) -> dict[str, Any]:
    """Глобальный анализ PPG: импульсы, задержка, надёжность и назначение 1:1.

    ``requested`` — запрошена ли PPG режимом; по умолчанию совпадает с
    ``ppg_ok`` для обратной совместимости. Если PPG запрошена, но канал
    непригоден (``ppg_ok=False``), возвращается ``available=False`` с
    причиной ``ppg_ok_false`` — решение остаётся за ЭКГ.
    """
    peaks = np.asarray(peaks, dtype=int)
    if requested is None:
        requested = bool(ppg_ok)
    if not requested:
        return _empty_info("not_requested", len(peaks), requested=False)
    if not ppg_ok or x.ndim < 2 or x.shape[1] < 2:
        return _empty_info("ppg_ok_false", len(peaks), requested=True)
    ppg = x[:, 1]
    finite = np.isfinite(ppg)
    if finite.mean() < 0.5:
        return _empty_info("missing", len(peaks), requested=True)
    zf = ppg[finite]
    if len(zf) < 3 or float(np.std(zf)) <= 0:
        return _empty_info("flat", len(peaks), requested=True)
    band = [float(p["ppg_band"][0]), min(float(p["ppg_band"][1]), fs * 0.45)]
    if band[1] <= band[0]:
        return _empty_info("band", len(peaks), requested=True)
    y = filtered(ppg, fs, band)
    if not np.isfinite(y).all():
        return _empty_info("nan", len(peaks), requested=True)
    yf = y[np.isfinite(y)]
    if len(yf) < 3 or float(np.std(yf)) <= 0:
        return _empty_info("flat", len(peaks), requested=True)
    best: dict[str, Any] | None = None
    for sign in (1, -1):
        pulses = _pulse_peaks(y, fs, p, sign)
        if len(pulses) < 2:
            continue
        info = _assign_pulses(peaks, pulses, fs, p, sign)
        if best is None:
            best = info
            continue
        key_new = (
            info["available"],
            info["assigned_fraction"],
            info["delay_consistency"],
            -(info["delay_mad_s"] if info["delay_mad_s"] is not None else np.inf),
            info["n_assigned"],
        )
        key_best = (
            best["available"],
            best["assigned_fraction"],
            best["delay_consistency"],
            -(best["delay_mad_s"] if best["delay_mad_s"] is not None else np.inf),
            best["n_assigned"],
        )
        if key_new > key_best:
            best = info
    if best is None:
        return _empty_info("few_pulses", len(peaks), requested=True)
    best["requested"] = True
    return best


def ppg_interval(
    peaks: np.ndarray,
    i: int,
    fs: int,
    p: dict[str, Any],
    ppg_info: dict[str, Any],
    hard_signal: dict[int, bool],
    valid_set: set[int],
    run_a: int,
    run_b: int,
) -> tuple[bool, bool | None, float | None, bool]:
    """Проверить PPG для интервала i по надёжным соседним ударам.

    Возвращает (доступна ли PPG для интервала, согласованы ли концы,
    ожидаемая задержка, есть ли непринятый импульс внутри интервала).
    Если для конца интервала нет импульса-кандидата, PPG для этого интервала
    не используется (возврат к режиму ЭКГ без штрафа).
    """
    if not ppg_info["available"]:
        return False, None, None, False
    delays = ppg_info["delays"]
    neighbor_delays: list[float] = []
    k = int(p["neighbor_k"])
    lo = max(run_a, i - k)
    hi = min(run_b + 1, i + k + 1)
    for j in range(lo, hi + 1):
        if j in (i, i + 1) or j < 0 or j >= len(peaks):
            continue
        adj = [k for k in (j - 1, j) if k in valid_set]
        if not adj:
            continue
        if any(hard_signal.get(k, True) for k in adj):
            continue
        if np.isfinite(delays[j]):
            neighbor_delays.append(float(delays[j]))
    expected = (
        float(np.median(neighbor_delays))
        if len(neighbor_delays) >= int(p["ppg_min_beats"])
        else ppg_info["median_delay"]
    )
    if expected is None:
        return False, None, None, False
    tol = float(p["ppg_delay_tolerance_s"])
    consistent_flags: list[bool] = []
    candidates = ppg_info.get("candidates")
    for j in (i, i + 1):
        delay = delays[j]
        if np.isfinite(delay):
            consistent_flags.append(abs(float(delay) - expected) <= tol)
            continue
        cand = (
            candidates[j]
            if candidates is not None and j < len(candidates)
            else np.array([], dtype=int)
        )
        free = [int(c) for c in cand if int(c) not in ppg_info["used"]]
        if not free:
            # Нет свободного импульса для конца интервала (импульс отсутствует
            # или уже назначен соседнему пику) — PPG локально неинформативна,
            # возвращаемся к режиму ЭКГ без штрафа.
            return False, None, expected, False
        # Свободный импульс есть, но его задержка вне допуска.
        consistent_flags.append(False)
    consistent = all(consistent_flags)
    pulses = ppg_info["pulses"]
    used = ppg_info["used"]
    inside = pulses[(pulses > peaks[i]) & (pulses < peaks[i + 1])]
    margin = int(round(float(p["candidate_min_distance_s"]) * fs))
    missed = False
    for pulse in inside:
        if int(pulse) in used:
            continue
        implied = int(pulse) - int(round(expected * fs))
        if peaks[i] + margin < implied < peaks[i + 1] - margin:
            missed = True
            break
    return True, consistent, expected, missed
