from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from .ppg import ppg_quality_ok
from .signal_processing import filtered
from .structures import Decision, IntervalResult

REJECTION_MODES = ("no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto")
MODE_ALIASES = {"v2": "v2_auto"}
DEFAULT_REJECTION_MODE = "v2_ecg"


PPG_MODES = {
    "no_rejection": "off",
    "legacy": "off",
    "v2_ecg": "off",
    "v2_ppg": "on",
    "v2_auto": "auto",
}


def mode_ppg_mode(mode: str) -> str:
    """Режим PPG для канонического режима браковщика."""
    return PPG_MODES[resolve_rejection_mode(mode)]


def mode_version(mode: str) -> str:
    """Версия алгоритма для таблиц и манифестов."""
    canonical = resolve_rejection_mode(mode)
    return "v2" if canonical.startswith("v2") else canonical


def mode_threshold(config: dict[str, Any], mode: str) -> float:
    """Фактический основной порог режима: accept_threshold v2 или threshold legacy."""
    canonical = resolve_rejection_mode(mode)
    if canonical == "no_rejection":
        return 0.0
    if canonical == "legacy":
        return float(config.get("threshold", 0.65))
    section = config.get("rejection_v2", {})
    if isinstance(section, dict) and "accept_threshold" in section:
        return float(section["accept_threshold"])
    return float(config.get("threshold", 0.65))


def resolve_rejection_mode(mode: str) -> str:
    """Каноническое имя режима; исторический ``v2`` — алиас ``v2_auto``."""
    canonical = MODE_ALIASES.get(mode, mode)
    if canonical not in REJECTION_MODES:
        raise ValueError(f"Неизвестный режим браковщика: {mode}")
    return canonical


def assess(x: np.ndarray, peaks: np.ndarray, fs: int, ppg_ok: bool):
    """Сходство с медианным комплексом, локальная ВЧ составляющая и задержка PPG."""
    half_window = int(0.12 * fs)
    scores = np.zeros(len(peaks))
    reasons = np.full(len(peaks), "incomplete", dtype="<U32")
    inside = np.flatnonzero((peaks >= half_window) & (peaks < len(x) - half_window))
    beats = x[peaks[inside, None] + np.arange(-half_window, half_window), 0]
    finite_beats = np.isfinite(beats).all(1)
    inside = inside[finite_beats]
    beats = beats[finite_beats]
    if len(beats) < 3:
        reasons[inside] = "too_few_beats"
        return scores, reasons
    beats -= beats.mean(1, keepdims=True)
    template = np.median(beats, axis=0)

    # 1. Сходство каждого комплекса с медианным шаблоном.
    template_similarity = (
        beats
        @ template
        / (np.linalg.norm(beats, axis=1) * np.linalg.norm(template) + 1e-12)
    )
    shape_score = np.clip(template_similarity, 0, 1)

    # 2. Гладкость: доля локальной ВЧ составляющей (вторая разность).
    roughness = np.std(np.diff(beats, n=2), axis=1) / (beats.std(1) + 1e-12)
    smoothness_score = np.clip(1.2 - 0.45 * roughness, 0, 1)

    # 3. Амплитуда относительно медианы по записи.
    amplitude = beats.std(1)
    amplitude_ratio = amplitude / (np.median(amplitude) + 1e-12)
    amplitude_scale = np.minimum.reduce(
        [
            np.ones_like(amplitude_ratio),
            amplitude_ratio * 3,
            3 / (amplitude_ratio + 1e-12),
        ]
    )

    scores[inside] = shape_score * smoothness_score * amplitude_scale
    factors = np.stack([shape_score, smoothness_score, amplitude_scale])
    reasons[inside] = np.array(["template", "roughness", "amplitude"])[
        factors.argmin(0)
    ]

    # 4. Поправка по задержке пульсовой волны относительно пиков ЭКГ.
    if x.shape[1] > 1 and ppg_ok:
        ppg_filtered = filtered(x[:, 1], fs, [0.5, 6])
        pulse_peaks = signal.find_peaks(
            ppg_filtered,
            distance=0.30 * fs,
            prominence=0.45 * np.std(ppg_filtered),
        )[0]
        if len(pulse_peaks):
            pulse_delay_s = (
                np.r_[pulse_peaks, len(ppg_filtered) + fs][
                    np.searchsorted(pulse_peaks, peaks + 0.10 * fs)
                ]
                - peaks
            ) / fs
            valid_delays = pulse_delay_s[pulse_delay_s < 0.6]
            if len(valid_delays) >= len(peaks) * 0.6:
                late_peaks = abs(pulse_delay_s - np.median(valid_delays)) > 0.12
                scores[late_peaks] *= 0.85
                reasons[late_peaks] = np.char.add(reasons[late_peaks], "+pulse_delay")
    return scores, reasons


def scores(x: np.ndarray, peaks: np.ndarray, fs: int, ppg_ok: bool) -> np.ndarray:
    return assess(x, peaks, fs, ppg_ok)[0]


def decision(i: int, sc: np.ndarray, reasons: np.ndarray, threshold: float) -> str:
    """Для отказа указывает слабейший пик и фактор с наименьшим множителем."""
    # Для RR берётся меньший из двух баллов; при равенстве — левый пик (j = i).
    j = i if sc[i] <= sc[i + 1] else i + 1
    if sc[j] >= threshold:
        return "accept"
    return ("left_" if i == j else "right_") + str(reasons[j])


def decision_struct(
    i: int, sc: np.ndarray, reasons: np.ndarray, threshold: float
) -> Decision:
    """Типизированное решение legacy-браковщика для границ новых модулей."""
    label = decision(i, sc, reasons, threshold)
    score = float(min(sc[i], sc[i + 1]))
    if label == "accept":
        return Decision(label="accept", reasons=(), score=score, version="legacy")
    return Decision(label="reject", reasons=(label,), score=score, version="legacy")


def assess_intervals_for_mode(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    mode: str = DEFAULT_REJECTION_MODE,
    config: dict[str, Any] | None = None,
    *,
    ppg_ok: bool | None = None,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
) -> list[IntervalResult]:
    """Интервальный браковщик с явным режимом.

    - ``v2_ecg`` — только ЭКГ, PPG не запрашивается и не влияет;
    - ``v2_ppg`` — PPG запрошена; при плохой/отсутствующей PPG решение
      возвращается к ЭКГ (``ppg_requested=True``, ``ppg_available=False``);
    - ``v2_auto`` (алиас ``v2``) — исторический v2: PPG подключается
      автоматически, если ``ppg_ok`` (или качество канала) пригодно;
    - ``no_rejection`` — все предложенные RR принимаются без браковки;
    - ``legacy`` — баллы по пикам, см. ``assess_mode``.
    """
    canonical = resolve_rejection_mode(mode)
    if canonical == "legacy":
        raise ValueError(
            "legacy возвращает баллы по пикам; используйте assess_mode или assess"
        )
    from .interval_rejection import _assess_core, assess_intervals_with_flags

    if canonical == "no_rejection":
        core, _ = _assess_core(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=False,
            ppg_requested=False,
        )
        out: list[IntervalResult] = []
        for item in core:
            decision = Decision(
                label="accept",
                reasons=("no_rejection",),
                score=None,
                version="no_rejection",
            )
            out.append(
                IntervalResult(
                    start=item.start,
                    end=item.end,
                    duration_s=item.duration_s,
                    decision=decision,
                    features=item.features,
                    legacy_score=item.legacy_score,
                    version="no_rejection",
                    ppg_requested=False,
                    ppg_available=False,
                    ppg_influenced=False,
                )
            )
        return out
    if canonical == "v2_ecg":
        return assess_intervals_with_flags(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=False,
            ppg_requested=False,
        )
    if ppg_ok is None:
        ppg_ok = ppg_quality_ok(x, fs, config) if config else False
    if canonical == "v2_ppg":
        return assess_intervals_with_flags(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=bool(ppg_ok),
            ppg_requested=True,
        )
    # v2_auto: историческое автоматическое подключение PPG.
    return assess_intervals_with_flags(
        x,
        peaks,
        fs,
        config,
        other_peaks=other_peaks,
        breaks=breaks,
        ppg_ok=bool(ppg_ok),
        ppg_requested=bool(ppg_ok),
    )


def assess_mode(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    ppg_ok: bool,
    mode: str = "legacy",
    config: dict[str, Any] | None = None,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
):
    """Диспетчер браковщика: legacy возвращает баллы по пикам, остальные — интервалы."""
    canonical = resolve_rejection_mode(mode)
    if canonical == "legacy":
        return assess(x, peaks, fs, ppg_ok)
    return assess_intervals_for_mode(
        x,
        peaks,
        fs,
        canonical,
        config,
        ppg_ok=ppg_ok,
        other_peaks=other_peaks,
        breaks=breaks,
    )
