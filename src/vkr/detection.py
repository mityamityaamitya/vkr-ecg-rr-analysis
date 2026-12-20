import logging

import numpy as np
from scipy import signal

from .data import runs, wfdb
from .signal_processing import filtered
from .structures import Peak

try:
    import neurokit2 as nk
except ImportError:
    nk = None

# Явный список запрошенных методов. Альтернативы energy/prominence
# запускаются только по явному имени; отсутствие зависимости у xqrs/neurokit
# даёт понятную ошибку, а не молчаливую подмену.
METHODS = ["xqrs", "neurokit"]


def detect(x: np.ndarray, fs: int, method: str) -> np.ndarray:
    """Независимые непрерывные участки. Индексы относительно входного блока."""
    ans = []
    for a, b in runs(np.isfinite(x)):
        z = x[a:b]
        if len(z) < fs * 2 or np.ptp(z) == 0:
            continue
        if method == "xqrs":
            if wfdb is None:
                raise ImportError(
                    "Детектор xqrs требует пакет wfdb; установите wfdb "
                    "или явно выберите energy/prominence"
                )
            from wfdb.processing import xqrs_detect

            peaks = xqrs_detect(z, fs, verbose=False)
        elif method == "neurokit":
            if nk is None:
                raise ImportError(
                    "Детектор neurokit требует пакет neurokit2; установите neurokit2 "
                    "или явно выберите energy/prominence"
                )
            clean = nk.ecg_clean(z, sampling_rate=fs, method="neurokit")
            _, info = nk.ecg_peaks(
                clean, sampling_rate=fs, method="neurokit", correct_artifacts=False
            )
            peaks = info["ECG_R_Peaks"]
        elif method in ("energy", "prominence"):
            y = abs(filtered(z, fs, [5, min(25, fs * 0.45)]))
            if method == "energy":
                length = int(0.10 * fs)
                score = np.convolve(y * y, np.ones(length) / length, "same")
                peaks = signal.find_peaks(
                    score, height=0.22 * np.percentile(score, 96), distance=0.28 * fs
                )[0]
                r = int(fs * 0.08)
                peaks = np.array(
                    [
                        max(0, p - r) + y[max(0, p - r) : p + r + 1].argmax()
                        for p in peaks
                    ],
                    dtype=int,
                )
            else:
                peaks = signal.find_peaks(
                    y, prominence=np.percentile(y, 95) * 0.65, distance=0.30 * fs
                )[0]
        else:
            raise ValueError(method)
        ans.extend(a + peaks)
    return np.asarray(ans, dtype=int)


def detect_peaks(x: np.ndarray, fs: int, method: str) -> list[Peak]:
    """Типизированная обёртка над detect для границ новых модулей."""
    return [Peak(sample=int(p), method=method) for p in detect(x, fs, method)]


def nk_quality(x: np.ndarray, fs: int):
    if nk is None:
        raise ImportError("nk_quality требует пакет neurokit2; установите neurokit2")
    out = {}
    for i, name in enumerate(["ecg", "ppg"][: x.shape[1]]):
        try:
            func = nk.ecg_quality if not i else nk.ppg_quality
            values = np.asarray(
                func(
                    x[:, i],
                    sampling_rate=fs,
                    method="averageQRS" if not i else "templatematch",
                )
            )
            out[name] = float(np.nanmean(values)) if np.isfinite(values).any() else None
        except (ValueError, IndexError, TypeError, ZeroDivisionError) as e:
            out[name] = None
            logging.warning("%s", e)
    return out


def intervals(peaks: np.ndarray, x: np.ndarray, fs: int):
    """Оставляет исходные номера пар, не пересекающих пропуски."""
    gap = np.cumsum(~np.isfinite(x))
    ix = np.flatnonzero(np.diff(gap[peaks]) == 0)
    return ix, 1000 * np.diff(peaks)[ix] / fs


def artificial(fs: int, seconds: int):
    t = np.arange(fs * seconds)
    truth = np.arange(fs // 2, len(t) - fs // 4, round(0.8 * fs))
    y = 0.02 * np.sin(t / fs * 2)
    for p in truth:
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2) + 0.18 * np.exp(
            -0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2
        )
    return y[:, None], truth
