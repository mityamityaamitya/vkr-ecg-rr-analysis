"""Единая функция решения по признакам и порогам браковщика v2.

Решение разделено на две части: причины, не зависящие от порога (жёсткие
hard-причины и причины review), и пограничный балл ``borderline_score``,
который зависит от ``accept_threshold``. Отсутствие балла (``score=None``)
не превращается в максимальную уверенность: без подтверждённых hard-причин
интервал уходит в ``review`` с причиной ``insufficient_context``.

Границы порогов: ``score == accept_threshold`` — ``accept``;
``score == reject_threshold`` — ``review`` (не ``reject``) при
``reject_threshold < accept_threshold``; при равных порогах равенство
порогу — ``accept``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from typing import Any

from .structures import Decision, DecisionLabel

HARD_REASONS = frozenset(
    {
        "flat",
        "near_constant",
        "low_variability",
        "saturation",
        "internal_candidate",
        "extra_peak",
    }
)
REVIEW_REASONS = frozenset(
    {
        "near_double_rr",
        "detector_disagreement",
        "neighbor_deficit",
        "short_pair_sum",
        "ppg_inconsistent",
        "ppg_missed_pulse",
        "edge_peak",
        "weak_internal_candidate",
        "low_shape_score",
        "insufficient_context",
        "borderline_score",
    }
)
BORDERLINE_REASON = "borderline_score"
INSUFFICIENT_CONTEXT = "insufficient_context"


def _dedupe(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def threshold_independent_reasons(reasons: Iterable[str]) -> tuple[str, ...]:
    """Причины, не зависящие от порога: всё, кроме ``borderline_score``."""
    return _dedupe(r for r in reasons if r != BORDERLINE_REASON)


def decide_from_features(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    *,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
) -> Decision:
    """Решение по причинам, баллу и параметрам порогов.

    ``params`` содержит ``accept_threshold`` и ``reject_threshold``.

    Приоритеты:
    1. любая hard-причина из ``HARD_REASONS`` — ``reject``;
    2. любая причина из ``REVIEW_REASONS`` или отсутствие балла
       (``score=None``, в том числе нечисловой балл) — ``review``;
    3. иначе сравнение с порогами: ``score < reject_threshold`` — ``reject``,
       ``score < accept_threshold`` — ``review`` с ``borderline_score``,
       иначе ``accept``.

    ``borderline_score`` из входных причин снимается: сам по себе он не
    фиксирует ``review``, а выставляется заново при сравнении с порогами.
    Поэтому при смене порога причина пересчитывается, и балл не ниже нового
    ``accept_threshold`` даёт ``accept``.

    Обе проверки порогов строгие (``<``), поэтому равенство границе зависит от
    соотношения порогов: при ``reject_threshold < accept_threshold``
    ``score == reject_threshold`` — ``review``, ``score == accept_threshold`` —
    ``accept``; при равных порогах (режим ``legacy``) ``score == threshold`` —
    ``accept``. Ноль — валидный балл и отличается от ``None``.
    """
    base = threshold_independent_reasons(reasons)
    if score is not None and not isfinite(score):
        score = None
    if score is None and INSUFFICIENT_CONTEXT not in base:
        base = base + (INSUFFICIENT_CONTEXT,)
    hard = any(r in HARD_REASONS for r in base)
    review = any(r in REVIEW_REASONS for r in base)
    flags = dict(
        ppg_requested=bool(ppg_requested),
        ppg_available=bool(ppg_available),
        ppg_influenced=bool(ppg_influenced),
    )
    if hard:
        return Decision(
            label="reject", reasons=base, score=score, version=version, **flags
        )
    # Причина review не зависит от порога: даже высокий балл не даёт accept.
    # borderline_score из входных причин снят выше, поэтому он не мешает
    # пересчёту решения при смене порога.
    # Отсутствие балла тоже сюда попадает: при score=None в base уже добавлен
    # insufficient_context (он входит в REVIEW_REASONS), поэтому review=True.
    # Явная проверка score is None нужна, чтобы сузить тип score до float ниже.
    if review or score is None:
        return Decision(
            label="review", reasons=base, score=score, version=version, **flags
        )
    reject_threshold = float(params["reject_threshold"])
    accept_threshold = float(params["accept_threshold"])
    if score < reject_threshold:
        return Decision(
            label="reject", reasons=base, score=score, version=version, **flags
        )
    if score < accept_threshold:
        return Decision(
            label="review",
            reasons=base + (BORDERLINE_REASON,),
            score=score,
            version=version,
            **flags,
        )
    return Decision(label="accept", reasons=base, score=score, version=version, **flags)


def decide_historical_lowered(
    base_label: str,
    reasons: Iterable[str],
    score: float | None,
    threshold: float,
) -> str:
    """Исторический пониженный порог v2.

    Возвращает в ``accept`` только интервалы, которые уже были ``accept`` на
    базовом пороге, либо интервалы с единственной причиной
    ``borderline_score`` и баллом не ниже нового порога. Остальные решения не
    меняются: это не полный пересчёт всех трёх решений из признаков.
    """
    if base_label == "accept":
        return "accept"
    reason_list = tuple(reasons)
    if (
        base_label == "review"
        and reason_list == (BORDERLINE_REASON,)
        and score is not None
        and isfinite(score)
        and float(score) >= float(threshold)
    ):
        return "accept"
    return base_label


def decide_at_threshold(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    accept_threshold: float | None = None,
    reject_threshold: float | None = None,
    *,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
) -> Decision:
    """Решение при заданных порогах без повторного поиска пиков."""
    p = dict(params)
    if accept_threshold is not None:
        p["accept_threshold"] = float(accept_threshold)
    if reject_threshold is not None:
        p["reject_threshold"] = float(reject_threshold)
    return decide_from_features(
        reasons,
        score,
        p,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version,
    )


def decide_for_mode(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    *,
    mode: str = "v2",
    threshold: float | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str | None = None,
) -> Decision:
    """Единая точка решения для всех режимов браковщика.

    - ``no_rejection`` — все предложенные RR принимаются, review=reject=0;
    - ``legacy`` — порог по баллу: ``score >= threshold`` — accept, иначе reject;
    - ``v2_ecg`` / ``v2_ppg`` / ``v2_auto`` (алиас ``v2``) — решение по
      признакам и порогам ``accept_threshold`` / ``reject_threshold``.
    """
    canonical = "v2_auto" if mode == "v2" else mode
    if canonical == "no_rejection":
        return Decision(
            label="accept",
            reasons=("no_rejection",),
            score=None,
            version=version or "no_rejection",
            ppg_requested=False,
            ppg_available=False,
            ppg_influenced=False,
        )
    if canonical == "legacy":
        t = float(threshold if threshold is not None else params.get("threshold", 0.65))
        legacy_params = {"accept_threshold": t, "reject_threshold": t}
        return decide_from_features(
            (),
            score,
            legacy_params,
            ppg_requested=False,
            ppg_available=False,
            ppg_influenced=False,
            version=version or "legacy",
        )
    return decide_at_threshold(
        reasons,
        score,
        params,
        accept_threshold=threshold,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version or "v2",
    )


def decide_all_thresholds_for_mode(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    thresholds: Iterable[float],
    *,
    mode: str = "v2",
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str | None = None,
) -> dict[float, Decision]:
    """Решения для каждого порога из одних признаков без повторного поиска пиков."""
    base_reasons = tuple(reasons)
    out: dict[float, Decision] = {}
    for threshold in thresholds:
        t = float(threshold)
        out[t] = decide_for_mode(
            base_reasons,
            score,
            params,
            mode=mode,
            threshold=t,
            ppg_requested=ppg_requested,
            ppg_available=ppg_available,
            ppg_influenced=ppg_influenced,
            version=version,
        )
    return out


def decide_all_thresholds(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    thresholds: Iterable[float],
    *,
    reject_threshold: float | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
) -> dict[float, Decision]:
    """Решения для каждого порога accept из одних и тех же признаков."""
    base_reasons = tuple(reasons)
    out: dict[float, Decision] = {}
    for threshold in thresholds:
        t = float(threshold)
        out[t] = decide_at_threshold(
            base_reasons,
            score,
            params,
            accept_threshold=t,
            reject_threshold=reject_threshold,
            ppg_requested=ppg_requested,
            ppg_available=ppg_available,
            ppg_influenced=ppg_influenced,
            version=version,
        )
    return out


def decision_counts(decisions: Iterable[Decision | str]) -> dict[str, int]:
    """Счётчики accept/review/reject и proposed (сумма трёх решений)."""
    counts = {"accept": 0, "review": 0, "reject": 0}
    for item in decisions:
        label: DecisionLabel | str = item.label if isinstance(item, Decision) else item
        if label not in counts:
            raise ValueError(f"Неизвестное решение: {label}")
        counts[str(label)] += 1
    counts["proposed"] = counts["accept"] + counts["review"] + counts["reject"]
    return counts


def assert_partition(counts: Mapping[str, int]) -> None:
    """Проверить, что accept + review + reject = proposed и счётчики неотрицательны."""
    for key in ("accept", "review", "reject"):
        if key not in counts:
            raise AssertionError(f"Нет счётчика {key}")
        if int(counts[key]) < 0:
            raise AssertionError(f"Отрицательный счётчик {key}")
    total = int(counts["accept"]) + int(counts["review"]) + int(counts["reject"])
    proposed = int(counts.get("proposed", total))
    if total != proposed:
        raise AssertionError(
            f"Нарушено разбиение: accept+review+reject={total}, proposed={proposed}"
        )


def decisions_by_threshold(
    reasons: Iterable[str],
    score: float | None,
    params: Mapping[str, Any],
    thresholds: Sequence[float],
    *,
    reject_threshold: float | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
) -> dict[float, Decision]:
    """Синоним ``decide_all_thresholds`` для явного имени в отчётах."""
    return decide_all_thresholds(
        reasons,
        score,
        params,
        thresholds,
        reject_threshold=reject_threshold,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version,
    )
