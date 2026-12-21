"""Структурированные метрики оценки v2 с числителями и знаменателями.

Пики сопоставляются один к одному с допуском ±100 мс существующей функцией
``match`` (минимальная ошибка, при равенстве более ранняя пара). RR сравниваются
только при соседстве и в предложениях, и в эталоне. Повторного сопоставления
после удаления предсказаний нет: маска выданных интервалов применяется к уже
посчитанным парам.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .decision import decide_for_mode
from .evaluation import NO_ESTIMATE, format_metric, match, metric

__all__ = [
    "NO_ESTIMATE",
    "aggregate_counts",
    "aggregate_stages",
    "evaluate_rr",
    "flatten_counts",
    "flatten_metrics",
    "format_metric",
    "metric",
    "metrics_from_counts",
    "peak_metrics",
    "stage_masks",
    "stage_masks_from_features",
]


def peak_metrics(
    ref: np.ndarray,
    pred: np.ndarray,
    fs: int,
    tolerance_ms: float = 100.0,
) -> dict[str, Any]:
    """Se, PPV, F1 детектора до браковки по сопоставлению пиков 1:1."""
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    idx = match(ref, pred, tolerance_ms * fs / 1000)
    tp = int((idx >= 0).sum())
    fp = int(len(pred) - tp)
    fn = int(len(ref) - tp)
    counts = {"tp": tp, "fp": fp, "fn": fn}
    metrics = {
        "se": metric(tp, len(ref)),
        "ppv": metric(tp, len(pred)),
        "f1": metric(2 * tp, len(pred) + len(ref)),
    }
    return {"counts": counts, "metrics": metrics}


def stage_masks(
    labels: Sequence[str] | np.ndarray | None,
    score: Sequence[float] | np.ndarray | None,
    threshold: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Маски этапов before/legacy/v2 на одних и тех же предложениях.

    ``labels`` — решения v2 (accept/reject/review). ``score`` — legacy-баллы
    интервалов (минимум двух пиков). Для legacy без score можно передать
    labels=None и score=None — тогда этап legacy пустой.
    """
    n = len(labels) if labels is not None else (len(score) if score is not None else 0)
    all_true = np.ones(n, dtype=bool)
    none = np.zeros(n, dtype=bool)
    out: dict[str, dict[str, np.ndarray]] = {
        "before": {"keep": all_true, "review": none, "reject": none},
    }
    if score is not None:
        sc = np.asarray(score, dtype=float)
        keep = sc >= threshold
        out["legacy"] = {"keep": keep, "review": none, "reject": ~keep}
    else:
        out["legacy"] = {"keep": none, "review": none, "reject": none}
    if labels is not None:
        lab = np.asarray(labels, dtype=object)
        out["v2"] = {
            "keep": lab == "accept",
            "review": lab == "review",
            "reject": lab == "reject",
        }
    else:
        out["v2"] = {"keep": none, "review": none, "reject": none}
    return out


def stage_masks_from_features(
    reasons: Sequence[Any],
    score: Sequence[float | None],
    params: Mapping[str, Any],
    thresholds: Sequence[float],
    *,
    mode: str = "v2",
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
) -> dict[float, dict[str, np.ndarray]]:
    """Маски решений для каждого порога из одних признаков.

    Для каждого порога все три решения (accept/review/reject) заново
    вычисляются единой функцией ``decision.decide_for_mode``; повторного
    поиска пиков и фильтрации только прежних accept нет.
    """
    reason_lists = [
        tuple(part for part in item.split("|") if part)
        if isinstance(item, str)
        else tuple(item)
        for item in reasons
    ]
    scores = list(score)
    out: dict[float, dict[str, np.ndarray]] = {}
    for threshold in thresholds:
        t = float(threshold)
        labels = [
            decide_for_mode(
                reason_lists[k],
                scores[k],
                params,
                mode=mode,
                threshold=t,
                ppg_requested=ppg_requested,
                ppg_available=ppg_available,
                ppg_influenced=ppg_influenced,
            ).label
            for k in range(len(reason_lists))
        ]
        arr = np.asarray(labels, dtype=object)
        out[t] = {
            "keep": arr == "accept",
            "review": arr == "review",
            "reject": arr == "reject",
        }
    return out


def _stage_counts(
    ref: np.ndarray,
    pred: np.ndarray,
    ix: np.ndarray,
    keep: np.ndarray,
    review: np.ndarray | None,
    complete: bool,
    idx: np.ndarray,
    ok: np.ndarray,
    error: np.ndarray,
    reject: np.ndarray | None = None,
    breaks: int = 0,
) -> dict[str, Any]:
    keep = np.asarray(keep, dtype=bool)
    valid = keep & ok
    issued = int(keep.sum())
    matched = int(valid.sum())
    bad = int((error[valid] > 50).sum())
    absolute_ms = float(error[valid].sum())
    review_count = (
        int(np.asarray(review, dtype=bool).sum()) if review is not None else 0
    )
    reference = max(0, len(ref) - 1)
    proposed = int(len(ix))
    if reject is not None:
        reject_count = int(np.asarray(reject, dtype=bool).sum())
    else:
        reject_count = max(0, proposed - issued - review_count)
    tp = int((idx >= 0).sum())
    return {
        "tp": tp,
        "fp": int(len(pred) - tp),
        "fn": int(len(ref) - tp),
        "proposed": proposed,
        "issued": issued,
        "matched": matched,
        "reference": reference,
        "absolute_ms": absolute_ms,
        "bad": bad,
        "unmatched_accepted": int(issued - matched),
        "review": review_count,
        "reject": reject_count,
        "breaks": int(breaks),
        "complete": bool(complete),
    }


def metrics_from_counts(counts: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Пересчитать все метрики из сумм счётчиков; пустой знаменатель — нет оценки."""
    tp = int(counts.get("tp", 0))
    fp = int(counts.get("fp", 0))
    fn = int(counts.get("fn", 0))
    proposed = int(counts.get("proposed", 0))
    issued = int(counts.get("issued", 0))
    matched = int(counts.get("matched", 0))
    reference = int(counts.get("reference", 0))
    absolute_ms = float(counts.get("absolute_ms", 0.0))
    bad = int(counts.get("bad", 0))
    unmatched = int(counts.get("unmatched_accepted", issued - matched))
    review = int(counts.get("review", 0))
    reject = int(counts.get("reject", max(0, proposed - issued - review)))
    breaks = int(counts.get("breaks", 0))
    complete = bool(counts.get("complete", False))
    wrong_num = (bad + issued - matched) if complete else None
    wrong_den = issued if complete else None
    return {
        "se": metric(tp, tp + fn),
        "ppv": metric(tp, tp + fp),
        "f1": metric(2 * tp, 2 * tp + fp + fn),
        "issued_share": metric(issued, proposed),
        "retained": metric(issued, proposed),
        "coverage": metric(matched, reference),
        "mae": metric(absolute_ms, matched),
        "over50": metric(bad, matched),
        "unmatched_accepted_share": metric(unmatched, issued),
        "wrong": metric(wrong_num, wrong_den),
        "review_share": metric(review, proposed),
        "reject_share": metric(reject, proposed),
        "breaks_share": metric(breaks, proposed + breaks),
    }


def evaluate_rr(
    ref: np.ndarray,
    pred: np.ndarray,
    fs: int,
    ix: np.ndarray,
    rr: np.ndarray,
    stages: Mapping[str, Mapping[str, np.ndarray]],
    *,
    complete: bool = False,
    tolerance_ms: float = 100.0,
    breaks: int = 0,
) -> dict[str, Any]:
    """Оценка RR по этапам на одних и тех же предложениях пиков.

    ``stages`` — словарь имя -> {"keep": bool-маска, "review": bool-маска}.
    Сопоставление пиков выполняется один раз; маски только выбирают интервалы.
    """
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    ix = np.asarray(ix, dtype=int)
    rr = np.asarray(rr, dtype=float)
    idx = match(ref, pred, tolerance_ms * fs / 1000)
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(len(ix), np.nan)
    if len(ix):
        error[ok] = abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    peaks = peak_metrics(ref, pred, fs, tolerance_ms)
    out_stages: dict[str, Any] = {}
    for name, masks in stages.items():
        keep = np.asarray(masks.get("keep", np.zeros(len(ix), dtype=bool)), dtype=bool)
        review = masks.get("review")
        reject = masks.get("reject")
        counts = _stage_counts(
            ref,
            pred,
            ix,
            keep,
            review,
            complete,
            idx,
            ok,
            error,
            reject=reject,
            breaks=breaks,
        )
        out_stages[name] = {
            "counts": counts,
            "metrics": metrics_from_counts(counts),
        }
    return {"peaks": peaks, "stages": out_stages}


def aggregate_counts(
    counts_list: Iterable[Mapping[str, Any]],
    *,
    complete: bool | None = None,
) -> dict[str, Any]:
    """Суммирует счётчики по записям/окнам; метрики считаются из сумм."""
    keys = (
        "tp",
        "fp",
        "fn",
        "proposed",
        "issued",
        "matched",
        "reference",
        "absolute_ms",
        "bad",
        "unmatched_accepted",
        "review",
        "reject",
        "breaks",
    )
    total: dict[str, Any] = {key: 0 for key in keys}
    total["absolute_ms"] = 0.0
    items = list(counts_list)
    for counts in items:
        for key in keys:
            total[key] += counts.get(key, 0)
    if complete is None:
        complete = bool(items[0].get("complete", False)) if items else False
    total["complete"] = bool(complete)
    return total


def aggregate_stages(
    rows: Iterable[Mapping[str, Any]],
    *,
    complete: bool | None = None,
) -> dict[str, Any]:
    """Агрегирует результаты evaluate_rr по списку записей/окон."""
    rows = list(rows)
    if not rows:
        return {"peaks": {"counts": {}, "metrics": {}}, "stages": {}}
    peak_keys = ("tp", "fp", "fn")
    peak_counts = {
        key: sum(int(row["peaks"]["counts"].get(key, 0)) for row in rows)
        for key in peak_keys
    }
    peak_metrics_out = {
        "se": metric(peak_counts["tp"], peak_counts["tp"] + peak_counts["fn"]),
        "ppv": metric(peak_counts["tp"], peak_counts["tp"] + peak_counts["fp"]),
        "f1": metric(
            2 * peak_counts["tp"],
            2 * peak_counts["tp"] + peak_counts["fp"] + peak_counts["fn"],
        ),
    }
    stage_names: list[str] = []
    for row in rows:
        for name in row["stages"]:
            if name not in stage_names:
                stage_names.append(name)
    stages: dict[str, Any] = {}
    for name in stage_names:
        counts = aggregate_counts(
            [row["stages"][name]["counts"] for row in rows if name in row["stages"]],
            complete=complete,
        )
        stages[name] = {"counts": counts, "metrics": metrics_from_counts(counts)}
    return {
        "peaks": {"counts": peak_counts, "metrics": peak_metrics_out},
        "stages": stages,
    }


def flatten_metrics(
    metrics: Mapping[str, Mapping[str, Any]],
    *,
    digits: int = 4,
) -> dict[str, Any]:
    """Плоская строка для CSV: числитель, знаменатель, значение/«нет оценки»."""
    out: dict[str, Any] = {}
    for name, item in metrics.items():
        out[f"{name}_num"] = item.get("numerator")
        out[f"{name}_den"] = item.get("denominator")
        out[name] = format_metric(item, digits)
        out[f"{name}_status"] = item.get("status", NO_ESTIMATE)
    return out


def flatten_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    return {f"count_{key}": value for key, value in counts.items()}
