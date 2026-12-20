import numpy as np

NO_ESTIMATE = "нет оценки"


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


def metric(numerator, denominator):
    """Метрика с числителем и знаменателем; пустой знаменатель — нет оценки."""
    if numerator is None or denominator is None or denominator == 0:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": None,
            "status": NO_ESTIMATE,
        }
    value = numerator / denominator
    if not np.isfinite(value):
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": None,
            "status": NO_ESTIMATE,
        }
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": float(value),
        "status": "ok",
    }


def format_metric(value, digits: int = 4) -> str:
    """Текстовое представление метрики: число или «нет оценки»."""
    if isinstance(value, dict):
        value = value.get("value")
    if value is None:
        return NO_ESTIMATE
    try:
        number = float(value)
    except TypeError, ValueError:
        return NO_ESTIMATE
    if not np.isfinite(number):
        return NO_ESTIMATE
    return f"{number:.{digits}f}"


def evaluate(ref, pred, fs, ix, rr, score, c, complete, labels=None):
    """Пики до браковки неизменны. Пары сравнимы только при соседстве в эталоне.

    Если переданы labels (accept/reject/review), review не считается выданным
    RR: на основном пороге выдаются только accept, доля review сохраняется
    отдельно. Для всех метрик сохраняются числитель и знаменатель.
    """
    idx = match(ref, pred, c["tolerance_ms"] * fs / 1000)
    tp = int((idx >= 0).sum())
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(len(ix), np.nan)
    error[ok] = abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    rows = []
    for cut in (0, c["threshold"], 0.85):
        if labels is None:
            keep = score >= cut
        elif cut == 0:
            keep = np.ones(len(ix), dtype=bool)
        elif cut == c["threshold"]:
            keep = labels == "accept"
        else:
            keep = (labels == "accept") & (score >= cut)
        valid = keep & ok
        k = int(keep.sum())
        m = int(valid.sum())
        bad = int((error[valid] > 50).sum())
        absolute_ms = float(error[valid].sum())
        reference = max(0, len(ref) - 1)
        review = int((labels == "review").sum()) if labels is not None else 0
        row = dict(
            cut=cut,
            tp=tp,
            fp=len(pred) - tp,
            fn=len(ref) - tp,
            se=div(tp, len(ref)),
            ppv=div(tp, len(pred)),
            f1=div(2 * tp, len(pred) + len(ref)),
            proposed=len(ix),
            issued=k,
            accepted=k,
            matched=m,
            reference=reference,
            absolute_ms=absolute_ms,
            bad=bad,
            mae=div(absolute_ms, m),
            over50=div(bad, m),
            retained=div(k, len(ix)),
            coverage=div(m, reference),
            unmatched_accepted=int(k - m),
            wrong=div(bad + k - m, k) if complete else np.nan,
            review=review,
            review_share=div(review, len(ix)),
            se_num=tp,
            se_den=len(ref),
            ppv_num=tp,
            ppv_den=len(pred),
            f1_num=2 * tp,
            f1_den=len(pred) + len(ref),
            issued_num=k,
            issued_den=len(ix),
            matched_num=m,
            matched_den=reference,
            mae_num=absolute_ms,
            mae_den=m,
            over50_num=bad,
            over50_den=m,
            retained_num=k,
            retained_den=len(ix),
            coverage_num=m,
            coverage_den=reference,
            unmatched_accepted_num=int(k - m),
            unmatched_accepted_den=k,
            wrong_num=(bad + k - m) if complete else None,
            wrong_den=k if complete else None,
            review_num=review,
            review_den=len(ix),
        )
        rows.append(row)
    return rows
