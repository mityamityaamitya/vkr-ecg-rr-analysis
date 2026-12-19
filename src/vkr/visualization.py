from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .data import F, runs


def filtered(x: np.ndarray, fs: int, band: list):
    """Фильтр Баттерворта без фазового сдвига, раздельно между пропусками."""
    sos = signal.butter(3, band, fs=fs, btype="bandpass", output="sos")
    y = np.full(len(x), np.nan)
    for i, j in runs(np.isfinite(x)):
        if j - i > 24:
            y[i:j] = signal.sosfiltfilt(sos, x[i:j])
    return y


def envelope(y: np.ndarray):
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


def plot(
    file: Path,
    title: str,
    x: np.ndarray,
    fs: int,
    offset: int,
    names: list,
    bands: list,
    other=None,
    peaks=None,
):
    fig, axes = plt.subplots(
        len(names), 1, sharex=True, squeeze=False, figsize=(12, 2.1 * len(names) + 1)
    )
    for i, (ax, name) in enumerate(zip(axes[:, 0], names)):
        raw = x[:, i]
        for y, label, color in [
            (raw, "Исходный", "#3d5a80"),
            (
                other[:, i]
                if other is not None
                else filtered(raw, fs, bands[int(name.startswith(("PLETH", "RESP")))]),
                "С помехой" if other is not None else "После фильтра",
                "#db6721",
            ),
        ]:
            ix = envelope(y)
            ax.plot(
                (ix + offset) / fs, y[ix], lw=0.8, color=color, label=label, alpha=0.85
            )
        if peaks is not None and not i:
            ax.scatter(
                (peaks + offset) / fs, raw[peaks], s=13, color="crimson", label="QRS"
            )
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=3, loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("От начала записи, с")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(F / file, dpi=110)
    plt.close(fig)
