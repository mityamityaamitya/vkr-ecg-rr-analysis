import numpy as np
from scipy import signal


def group(patient: str, dev: str) -> tuple[str, str]:
    key = "c06" if patient == "c05" else patient
    return key, "dev" if key == dev else "test"


def quality(x: np.ndarray, fs: int, ch: int, c: dict) -> dict:
    """Оценка одного окна. Пропуски исключают спектральную оценку."""
    valid = np.isfinite(x)
    z = x[valid]
    out: dict = dict(
        missing=1 - valid.mean(),
        flat=np.nan,
        rail=np.nan,
        span=np.nan,
        drift=np.nan,
        high=np.nan,
        similarity=np.nan,
        category="unusable",
        reason="missing",
        ambiguous=False,
    )
    if not len(z):
        return out
    lo, hi = np.percentile(z, [1, 99])
    out.update(
        span=hi - lo,
        flat=np.mean((np.diff(x) == 0) & valid[1:]),
        rail=np.mean((z == z.min()) | (z == z.max())),
    )
    if not valid.all():
        return out
    if hi <= lo or out["flat"] > 0.95:
        out.update(reason="constant")
        return out
    f, p = signal.welch(x, fs, nperseg=4 * fs, detrend="constant")
    out.update(
        drift=p[f < 0.5].sum() / p.sum(), high=p[f >= c["hf"][ch]].sum() / p.sum()
    )
    # Повторяемость формы около наиболее выраженных экстремумов
    y = x - np.median(x)
    if not ch:
        y = np.abs(y)
    peaks = signal.find_peaks(y, distance=0.35 * fs, prominence=0.22 * (hi - lo))[0]
    r = int(fs * (0.25 if ch else 0.1))
    centers = peaks[(peaks >= r) & (peaks < len(x) - r)]
    if len(centers) >= 4:
        beats = x[centers[:, None] + np.arange(-r, r)]
        beats -= beats.mean(1, keepdims=True)
        template = np.median(beats, axis=0)
        out["similarity"] = np.median(
            beats
            @ template
            / (np.linalg.norm(beats, axis=1) * np.linalg.norm(template) + 1e-14)
        )
    reasons = [key for key in ("flat", "rail", "drift", "high") if out[key] > c[key]]
    uncertain = not out["similarity"] >= c["similarity"]
    out.update(
        category="noisy" if reasons else "uncertain" if uncertain else "clean",
        reason="|".join(reasons) or ("shape" if uncertain else ""),
        ambiguous=uncertain,
    )
    return out
