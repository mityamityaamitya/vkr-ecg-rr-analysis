"""Тесты единой функции решения и пересчёта порогов."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from vkr.decision import (
    BORDERLINE_REASON,
    HARD_REASONS,
    INSUFFICIENT_CONTEXT,
    REVIEW_REASONS,
    assert_partition,
    decide_all_thresholds,
    decide_at_threshold,
    decide_from_features,
    decision_counts,
    threshold_independent_reasons,
)
from vkr.detection import artificial
from vkr.interval_rejection import (
    assess_intervals,
    assess_intervals_multi,
    rejection_params,
)
from vkr.structures import Decision

ROOT = Path(__file__).resolve().parents[1]
C2 = json.loads((ROOT / "configs/v2.json").read_text())
PARAMS = rejection_params(C2)


def test_base_config_and_v2_report_actual_cut():
    from vkr.rejection import mode_threshold

    for config in ({"threshold": 0.59}, C2):
        assert rejection_params(config)["accept_threshold"] == mode_threshold(
            config, "v2_ecg"
        )


def test_threshold_independent_reasons_separates_borderline():
    reasons = ("flat", "near_double_rr", BORDERLINE_REASON, "flat")
    assert threshold_independent_reasons(reasons) == ("flat", "near_double_rr")
    assert BORDERLINE_REASON in REVIEW_REASONS
    assert "flat" in HARD_REASONS
    assert INSUFFICIENT_CONTEXT in REVIEW_REASONS


def test_decide_from_features_hard_and_review_priority():
    hard = decide_from_features(("flat",), 0.99, PARAMS)
    assert hard.label == "reject"
    assert hard.reasons == ("flat",)
    assert hard.score == 0.99

    review = decide_from_features(("near_double_rr",), 0.99, PARAMS)
    assert review.label == "review"
    assert review.reasons == ("near_double_rr",)

    # hard важнее review и порога
    both = decide_from_features(("near_double_rr", "flat"), 0.99, PARAMS)
    assert both.label == "reject"
    assert both.reasons == ("near_double_rr", "flat")


def test_missing_score_is_explicit_review_not_max_confidence():
    decision = decide_from_features((), None, PARAMS)
    assert decision.label == "review"
    assert decision.score is None
    assert decision.reasons == (INSUFFICIENT_CONTEXT,)

    # Подтверждённая потеря сигнала сохраняет приоритет reject.
    hard = decide_from_features(("flat",), None, PARAMS)
    assert hard.label == "reject"
    assert hard.score is None
    assert "flat" in hard.reasons
    assert INSUFFICIENT_CONTEXT in hard.reasons

    review = decide_from_features(("near_double_rr",), None, PARAMS)
    assert review.label == "review"
    assert review.score is None
    assert "near_double_rr" in review.reasons
    assert INSUFFICIENT_CONTEXT in review.reasons


def test_threshold_boundaries_equality():
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    # score == accept_threshold -> accept
    assert decide_from_features((), 0.75, params).label == "accept"
    # score == reject_threshold -> review, не reject
    at_reject = decide_from_features((), 0.35, params)
    assert at_reject.label == "review"
    assert BORDERLINE_REASON in at_reject.reasons
    # чуть ниже reject -> reject
    assert decide_from_features((), 0.3499, params).label == "reject"
    # между порогами -> review с borderline_score
    between = decide_from_features((), 0.5, params)
    assert between.label == "review"
    assert between.reasons == (BORDERLINE_REASON,)
    # выше accept -> accept
    assert decide_from_features((), 0.7501, params).label == "accept"


def test_decide_at_threshold_and_all_thresholds():
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    reasons = ("near_double_rr",)
    score = 0.6
    # Причина review не зависит от порога.
    for t in (0.5, 0.65, 0.75, 0.85):
        d = decide_at_threshold(reasons, score, params, accept_threshold=t)
        assert d.label == "review"
        assert d.reasons == ("near_double_rr",)

    # Балл без причин: на разных порогах получаются все три решения.
    thresholds = [0.5, 0.65, 0.75, 0.85]
    all_decisions = decide_all_thresholds((), 0.6, params, thresholds)
    assert set(all_decisions) == set(thresholds)
    assert all_decisions[0.5].label == "accept"
    assert all_decisions[0.65].label == "review"
    assert all_decisions[0.75].label == "review"
    assert all_decisions[0.85].label == "review"
    # Прямой вызов на тех же входах совпадает.
    for t in thresholds:
        direct = decide_at_threshold((), 0.6, params, accept_threshold=t)
        assert all_decisions[t] == direct

    # Нижний порог возвращает review -> accept, а не только фильтрует прежние accept.
    low = decide_all_thresholds((), 0.6, params, [0.5, 0.75])
    assert low[0.75].label == "review"
    assert low[0.5].label == "accept"
    # При смене reject_threshold reject может стать review.
    assert decide_at_threshold((), 0.3, params, accept_threshold=0.75).label == "reject"
    relaxed = decide_at_threshold(
        (), 0.3, params, accept_threshold=0.75, reject_threshold=0.2
    )
    assert relaxed.label == "review"
    assert BORDERLINE_REASON in relaxed.reasons


def test_decision_counts_and_partition():
    decisions = [
        Decision(label="accept"),
        Decision(label="review"),
        Decision(label="reject"),
        Decision(label="accept"),
    ]
    counts = decision_counts(decisions)
    assert counts == {"accept": 2, "review": 1, "reject": 1, "proposed": 4}
    assert_partition(counts)
    assert decision_counts(["accept", "review"]) == {
        "accept": 1,
        "review": 1,
        "reject": 0,
        "proposed": 2,
    }
    with pytest.raises(AssertionError):
        assert_partition({"accept": 1, "review": 1, "reject": 1, "proposed": 4})
    with pytest.raises(ValueError):
        decision_counts(["unknown"])


def test_assess_intervals_multi_matches_direct_calls():
    fs = 100
    x, truth = artificial(fs, 30)
    # Ослабляем один комплекс: legacy_score около 0.6 -> borderline на 0.75.
    y = x.copy()
    p = int(truth[10])
    y[p - 12 : p + 12, 0] *= 0.2
    thresholds = [0.5, 0.65, 0.75, 0.85]
    multi = assess_intervals_multi(y, truth, fs, C2, thresholds)
    assert set(multi) == set(thresholds)
    for t in thresholds:
        cfg = json.loads(json.dumps(C2))
        cfg["rejection_v2"]["accept_threshold"] = t
        direct = assess_intervals(y, truth, fs, cfg)
        assert [r.decision for r in multi[t]] == [r.decision for r in direct]
        assert [r.features for r in multi[t]] == [r.features for r in direct]
        counts = decision_counts([r.decision for r in multi[t]])
        assert_partition(counts)
        assert counts["proposed"] == len(multi[t])
    # Более мягкий порог возвращает интервалы, которые при 0.75 были review.
    labels_75 = [r.decision.label for r in multi[0.75]]
    labels_50 = [r.decision.label for r in multi[0.5]]
    assert any(a == "review" and b == "accept" for a, b in zip(labels_75, labels_50))
    # Пики и признаки не меняются между порогами.
    assert [r.start for r in multi[0.5]] == [r.start for r in multi[0.75]]
    assert [r.end for r in multi[0.5]] == [r.end for r in multi[0.75]]


def test_assess_intervals_multi_ppg_influenced_depends_on_threshold():
    fs = 100
    x, truth = artificial(fs, 30)
    rng = np.random.default_rng(0)
    ecg = x[:, 0] + 0.05 * rng.standard_normal(len(x))
    t = np.arange(len(x))
    ppg = np.zeros(len(x))
    for k, peak in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        ppg += np.exp(-0.5 * ((t - (peak + delay * fs)) / (0.05 * fs)) ** 2)
    data = np.column_stack([ecg, ppg])
    thresholds = (0.6, 0.95)
    multi_ppg = assess_intervals_multi(data, truth, fs, C2, thresholds, ppg_ok=True)
    multi_ecg = assess_intervals_multi(data, truth, fs, C2, thresholds, ppg_ok=False)

    def check_all_intervals(threshold):
        """Флаг влияния PPG на каждом интервале равен смене метки относительно ЭКГ."""
        ppg_results = multi_ppg[threshold]
        ecg_results = multi_ecg[threshold]
        assert len(ppg_results) == len(ecg_results)
        for r_ppg, r_ecg in zip(ppg_results, ecg_results):
            assert (r_ppg.start, r_ppg.end) == (r_ecg.start, r_ecg.end)
            expected = r_ppg.decision.label != r_ecg.decision.label
            if not r_ppg.ppg_available:
                assert expected is False, "флаг без локальной PPG невозможен"
            assert r_ppg.ppg_influenced == expected
            assert r_ppg.decision.ppg_influenced == expected
            assert r_ppg.features.ppg_influenced == expected
            assert r_ecg.ppg_influenced is False
            assert r_ecg.decision.ppg_influenced is False
            assert r_ecg.features.ppg_influenced is False
        return ppg_results

    at_06 = check_all_intervals(0.6)
    at_095 = check_all_intervals(0.95)

    # 0.60: ЭКГ приняла бы интервал, PPG переводит его в review — флаг влияния есть.
    # 0.95: ЭКГ сама уходит в review, метка не меняется — флаг сбрасывается.
    influenced = [r for r in at_06 if r.ppg_influenced]
    assert influenced, "нет интервала, где PPG влияет при 0.60"
    rr_pairs = set(zip(truth[:-1], truth[1:]))
    for r in influenced:
        assert (r.start, r.end) in rr_pairs
        assert r.decision.label == "review"
        assert "ppg_inconsistent" in r.decision.reasons
    by_start_095 = {r.start: r for r in at_095}
    reset = [r for r in influenced if not by_start_095[r.start].ppg_influenced]
    assert reset, "нет интервала, где флаг влияния сбрасывается при 0.95"
    for r in reset:
        unchanged = by_start_095[r.start]
        assert (unchanged.start, unchanged.end) == (r.start, r.end)
        assert unchanged.decision.label == "review"


def test_zero_score_is_not_none():
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    zero = decide_from_features((), 0.0, params)
    assert zero.label == "reject"
    assert zero.score == 0.0
    assert zero.reasons == ()

    missing = decide_from_features((), None, params)
    assert missing.label == "review"
    assert missing.score is None
    assert INSUFFICIENT_CONTEXT in missing.reasons


@pytest.mark.parametrize("reason", sorted(HARD_REASONS))
def test_every_hard_reason_rejects(reason):
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    decision = decide_from_features((reason,), 0.99, params)
    assert decision.label == "reject"
    assert decision.reasons == (reason,)


@pytest.mark.parametrize("reason", sorted(REVIEW_REASONS - {BORDERLINE_REASON}))
def test_every_review_reason_reviews(reason):
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    decision = decide_from_features((reason,), 0.99, params)
    assert decision.label == "review"
    assert decision.reasons == (reason,)


def test_reason_order_preserved():
    params = {"accept_threshold": 0.75, "reject_threshold": 0.35}
    # Дубли причин убираются с сохранением исходного порядка.
    decision = decide_from_features(
        ("low_shape_score", "near_double_rr", "low_shape_score"), 0.5, params
    )
    assert decision.label == "review"
    assert decision.reasons == ("low_shape_score", "near_double_rr")

    # borderline_score добавляется в конец, когда до сравнения с порогами доходит:
    # причина вне HARD/REVIEW не переводит решение в reject/review сама по себе.
    borderline = decide_from_features(("custom_reason", "custom_reason"), 0.5, params)
    assert borderline.label == "review"
    assert borderline.reasons == ("custom_reason", BORDERLINE_REASON)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_cannot_be_accepted(score):
    decision = decide_from_features((), score, PARAMS)
    assert decision.label == "review"
    assert decision.score is None and INSUFFICIENT_CONTEXT in decision.reasons
    assert decide_from_features(("flat",), score, PARAMS).label == "reject"
