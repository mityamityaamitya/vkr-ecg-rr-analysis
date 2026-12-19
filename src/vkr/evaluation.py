import numpy as np


def match(ref: np.ndarray, pred: np.ndarray, tol: float):
    """Минимальная ошибка первой, при равенстве более ранняя пара."""
    candidates = []
    for i, p in enumerate(pred):
        for j in range(
            np.searchsorted(ref, p - tol), np.searchsorted(ref, p + tol, "right")
        ):
            candidates.append((abs(p - ref[j]), i, j))
    used = set()
    idx = np.full(len(pred), -1)
    for _, i, j in sorted(candidates):
        if j not in used and idx[i] < 0:
            idx[i] = j
            used.add(j)
    return idx


def div(a, b):
    return a / b if b else np.nan


def evaluate(ref, pred, fs, ix, rr, score, c, complete):
    """Пики до браковки неизменны. Пары сравнимы только при соседстве в эталоне."""
    idx = match(ref, pred, c["tolerance_ms"] * fs / 1000)
    tp = int((idx >= 0).sum())
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(len(ix), np.nan)
    error[ok] = abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    rows = []
    for cut in (0, c["threshold"], 0.85):
        keep = score >= cut
        valid = keep & ok
        k = keep.sum()
        m = valid.sum()
        bad = (error[valid] > 50).sum()
        rows.append(
            dict(
                cut=cut,
                tp=tp,
                fp=len(pred) - tp,
                fn=len(ref) - tp,
                se=div(tp, len(ref)),
                ppv=div(tp, len(pred)),
                f1=div(2 * tp, len(pred) + len(ref)),
                proposed=len(ix),
                accepted=k,
                matched=m,
                reference=max(0, len(ref) - 1),
                absolute_ms=error[valid].sum(),
                bad=bad,
                mae=div(error[valid].sum(), m),
                over50=div(bad, m),
                retained=div(k, len(ix)),
                coverage=div(m, max(0, len(ref) - 1)),
                wrong=div(bad + k - m, k) if complete else np.nan,
            )
        )
    return rows
