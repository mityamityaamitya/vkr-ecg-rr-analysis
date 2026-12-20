import numpy as np
from scipy import signal

from .signal_processing import filtered
from .structures import Decision


def assess(x: np.ndarray, peaks: np.ndarray, fs: int, ppg_ok: bool):
    """Сходство с медианным комплексом, локальная ВЧ составляющая и задержка PPG."""
    r = int(0.12 * fs)
    values = np.zeros(len(peaks))
    reasons = np.full(len(peaks), "incomplete", dtype="<U32")
    inside = np.flatnonzero((peaks >= r) & (peaks < len(x) - r))
    beats = x[peaks[inside, None] + np.arange(-r, r), 0]
    good = np.isfinite(beats).all(1)
    inside = inside[good]
    beats = beats[good]
    if len(beats) < 3:
        reasons[inside] = "too_few_beats"
        return values, reasons
    beats -= beats.mean(1, keepdims=True)
    template = np.median(beats, axis=0)
    corr = (
        beats
        @ template
        / (np.linalg.norm(beats, axis=1) * np.linalg.norm(template) + 1e-12)
    )
    rough = np.std(np.diff(beats, n=2), axis=1) / (beats.std(1) + 1e-12)
    amplitude = beats.std(1)
    ratio = amplitude / (np.median(amplitude) + 1e-12)
    shape = np.clip(corr, 0, 1)
    smooth = np.clip(1.2 - 0.45 * rough, 0, 1)
    scale = np.minimum.reduce([np.ones_like(ratio), ratio * 3, 3 / (ratio + 1e-12)])
    values[inside] = shape * smooth * scale
    factors = np.stack([shape, smooth, scale])
    reasons[inside] = np.array(["template", "roughness", "amplitude"])[
        factors.argmin(0)
    ]
    if x.shape[1] > 1 and ppg_ok:
        y = filtered(x[:, 1], fs, [0.5, 6])
        pulses = signal.find_peaks(y, distance=0.30 * fs, prominence=0.45 * np.std(y))[
            0
        ]
        if len(pulses):
            delay = (
                np.r_[pulses, len(y) + fs][np.searchsorted(pulses, peaks + 0.10 * fs)]
                - peaks
            ) / fs
            valid = delay[delay < 0.6]
            if len(valid) >= len(peaks) * 0.6:
                late = abs(delay - np.median(valid)) > 0.12
                values[late] *= 0.85
                reasons[late] = np.char.add(reasons[late], "+pulse_delay")
    return values, reasons


def scores(x: np.ndarray, peaks: np.ndarray, fs: int, ppg_ok: bool) -> np.ndarray:
    return assess(x, peaks, fs, ppg_ok)[0]


def decision(i: int, sc: np.ndarray, reasons: np.ndarray, threshold: float) -> str:
    """Для отказа указывает слабейший пик и фактор с наименьшим множителем."""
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


def assess_mode(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    ppg_ok: bool,
    mode: str = "legacy",
    config: dict | None = None,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | list[int] | None = None,
):
    """Диспетчер браковщика: legacy возвращает баллы по пикам, v2 — интервалы."""
    if mode == "legacy":
        return assess(x, peaks, fs, ppg_ok)
    if mode == "v2":
        from .interval_rejection import assess_intervals

        return assess_intervals(
            x,
            peaks,
            fs,
            config,
            other_peaks=other_peaks,
            breaks=breaks,
            ppg_ok=ppg_ok,
        )
    raise ValueError(f"Неизвестный режим браковщика: {mode}")
