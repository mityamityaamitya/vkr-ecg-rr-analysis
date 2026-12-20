"""Общая фильтрация и прореживание для визуализации, детекции и браковки."""

import numpy as np
from scipy import signal

from .data import runs


def filtered(x: np.ndarray, fs: int, band: list) -> np.ndarray:
    """Фильтр Баттерворта без фазового сдвига, раздельно между пропусками."""
    sos = signal.butter(3, band, fs=fs, btype="bandpass", output="sos")
    y = np.full(len(x), np.nan)
    for i, j in runs(np.isfinite(x)):
        if j - i > 24:
            y[i:j] = signal.sosfiltfilt(sos, x[i:j])
    return y


def envelope(y: np.ndarray) -> np.ndarray:
    """Показать оба экстремума каждого блока в порядке появления."""
    k = max(1, len(y) // 1800)
    if k == 1:
        return np.arange(len(y))
    n = len(y) // k * k
    b = y[:n].reshape(-1, k)
    return np.r_[
        np.sort(np.stack([b.argmin(1), b.argmax(1)], 1), 1).ravel()
        + np.repeat(np.arange(0, n, k), 2),
        np.arange(n, len(y)),
    ]
