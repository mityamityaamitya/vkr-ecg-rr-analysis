"""Сопоставление пиков и метрики RR с единой функцией решения.

Пики до браковки неизменны. Пары сравнимы только при соседстве в эталоне.
Для каждого порога решения accept/review/reject заново пересчитываются из
признаков (причин и балла) через ``decision.decide_for_mode``; более мягкий
режим не получается фильтрацией только прежних accept. Разрывы/пропуски
учитываются отдельно от proposed. При пустом знаменателе значение метрики —
«нет оценки», а не nan/0.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .decision import decide_for_mode, decision_counts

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


def ratio_value(numerator, denominator):
    """Значение отношения или «нет оценки» при пустом/нечисловом знаменателе."""
    if numerator is None or denominator is None:
        return NO_ESTIMATE
    try:
        den = float(denominator)
        num = float(numerator)
    except TypeError, ValueError:
        return NO_ESTIMATE
    if den == 0 or not np.isfinite(den) or not np.isfinite(num):
        return NO_ESTIMATE
    value = num / den
    return float(value) if np.isfinite(value) else NO_ESTIMATE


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


def _as_reasons(item: Any) -> tuple[str, ...]:
    if item is None:
        return ()
    if isinstance(item, str):
        return tuple(part for part in item.split("|") if part)
    return tuple(str(part) for part in item if str(part))


def _as_score(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value in ("", "None", "nan", NO_ESTIMATE):
            return None
        value = float(value)
    number = float(value)
    return number if np.isfinite(number) else None


def _mode_defaults(c: dict[str, Any], mode: str | None, labels) -> str:
    if mode is not None:
        return "v2_auto" if mode == "v2" else mode
    if labels is not None or "rejection_v2" in c:
        return "v2_auto"
    return "legacy"


def _params_for(c: dict[str, Any], canonical: str) -> dict[str, Any]:
    if canonical == "legacy":
        t = float(c.get("threshold", 0.65))
        return {"accept_threshold": t, "reject_threshold": t}
    if canonical == "no_rejection":
        return {"accept_threshold": 0.0, "reject_threshold": 0.0}
    section = c.get("rejection_v2", {})
    params = dict(section) if isinstance(section, dict) else {}
    params.setdefault("accept_threshold", float(c.get("threshold", 0.65)))
    params.setdefault("reject_threshold", 0.35)
    return params


def _ppg_mode_for(canonical: str) -> str:
    if canonical == "v2_ppg":
        return "on"
    if canonical == "v2_auto":
        return "auto"
    return "off"


def evaluate(
    ref,
    pred,
    fs,
    ix,
    rr,
    score,
    c,
    complete,
    labels=None,
    *,
    reasons=None,
    mode: str | None = None,
    params: dict[str, Any] | None = None,
    threshold: float | None = None,
    breaks: int = 0,
    version: str | None = None,
    rejection_mode: str | None = None,
    ppg_mode: str | None = None,
    detector: str | None = None,
    cuts: list[float] | None = None,
):
    """Метрики RR по порогам с пересчётом всех трёх решений из признаков.

    ``reasons`` — причины каждого интервала (строка через ``|`` или кортеж),
    ``score`` — балл (может быть None). ``labels`` оставлен для совместимости:
    если причины не переданы, на основном пороге используются готовые метки.
    """
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    ix = np.asarray(ix, dtype=int)
    rr = np.asarray(rr, dtype=float)
    n = len(ix)
    canonical = _mode_defaults(c, mode, labels)
    if params is None:
        params = _params_for(c, canonical)
    else:
        params = dict(params)
        params.setdefault("accept_threshold", float(c.get("threshold", 0.65)))
        params.setdefault("reject_threshold", 0.35)
    if threshold is None:
        if canonical == "legacy":
            threshold = float(c.get("threshold", 0.65))
        elif canonical == "no_rejection":
            threshold = 0.0
        else:
            threshold = float(params["accept_threshold"])
    threshold = float(threshold)
    if version is None:
        version = (
            "no_rejection"
            if canonical == "no_rejection"
            else "legacy"
            if canonical == "legacy"
            else "v2"
        )
    if rejection_mode is None:
        rejection_mode = canonical
    if ppg_mode is None:
        ppg_mode = _ppg_mode_for(canonical)
    if detector is None:
        detector = ""
    if cuts is None:
        if canonical == "no_rejection":
            cuts = [0.0]
        else:
            cuts = []
            for value in (0.0, threshold, 0.85):
                if float(value) not in cuts:
                    cuts.append(float(value))
    scores = [_as_score(value) for value in score]
    if reasons is None:
        reasons_list: list[tuple[str, ...]] = [() for _ in range(n)]
    else:
        reasons_list = [_as_reasons(item) for item in reasons]
    if labels is not None:
        labels_list = [str(item) for item in labels]
    else:
        labels_list = []

    idx = match(ref, pred, c["tolerance_ms"] * fs / 1000)
    tp = int((idx >= 0).sum())
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(n, np.nan)
    if n:
        error[ok] = abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    reference = max(0, len(ref) - 1)
    rows = []
    for cut in cuts:
        cut = float(cut)
        if cut == 0.0 or canonical == "no_rejection":
            decisions = ["accept"] * n
        elif reasons is None and labels_list and abs(cut - threshold) < 1e-12:
            decisions = labels_list
        else:
            decisions = [
                decide_for_mode(
                    reasons_list[k],
                    scores[k],
                    params,
                    mode=canonical,
                    threshold=cut,
                    version=version,
                ).label
                for k in range(n)
            ]
        counts = decision_counts(decisions)
        accept = counts["accept"]
        review = counts["review"]
        reject = counts["reject"]
        proposed = counts["proposed"]
        keep = np.array([d == "accept" for d in decisions], dtype=bool)
        valid = keep & ok
        matched = int(valid.sum())
        bad = int((error[valid] > 50).sum())
        absolute_ms = float(error[valid].sum())
        wrong_num = (bad + accept - matched) if complete else None
        wrong_den = accept if complete else None
        row = dict(
            cut=cut,
            threshold=cut,
            version=version,
            rejection_mode=rejection_mode,
            ppg_mode=ppg_mode,
            detector=detector,
            breaks=int(breaks),
            tp=tp,
            fp=len(pred) - tp,
            fn=len(ref) - tp,
            se=ratio_value(tp, len(ref)),
            ppv=ratio_value(tp, len(pred)),
            f1=ratio_value(2 * tp, len(pred) + len(ref)),
            proposed=proposed,
            accepted=accept,
            issued=accept,
            review=review,
            reject=reject,
            matched=matched,
            reference=reference,
            absolute_ms=absolute_ms,
            bad=bad,
            mae=ratio_value(absolute_ms, matched),
            over50=ratio_value(bad, matched),
            retained=ratio_value(accept, proposed),
            coverage=ratio_value(matched, reference),
            unmatched_accepted=int(accept - matched),
            wrong=ratio_value(wrong_num, wrong_den),
            review_share=ratio_value(review, proposed),
            reject_share=ratio_value(reject, proposed),
            se_num=tp,
            se_den=len(ref),
            ppv_num=tp,
            ppv_den=len(pred),
            f1_num=2 * tp,
            f1_den=len(pred) + len(ref),
            issued_num=accept,
            issued_den=proposed,
            accepted_num=accept,
            accepted_den=proposed,
            proposed_num=proposed,
            proposed_den=proposed,
            matched_num=matched,
            matched_den=reference,
            mae_num=absolute_ms,
            mae_den=matched,
            over50_num=bad,
            over50_den=matched,
            retained_num=accept,
            retained_den=proposed,
            coverage_num=matched,
            coverage_den=reference,
            unmatched_accepted_num=int(accept - matched),
            unmatched_accepted_den=accept,
            wrong_num=wrong_num,
            wrong_den=wrong_den,
            review_num=review,
            review_den=proposed,
            reject_num=reject,
            reject_den=proposed,
            breaks_num=int(breaks),
            breaks_den=proposed + int(breaks),
        )
        rows.append(row)
    return rows
