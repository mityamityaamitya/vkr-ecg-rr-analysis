"""Проверки чистых пояснений к решениям браковщика без Streamlit и Plotly."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from app import explanations, intervals  # noqa: E402
from vkr.decision import (  # noqa: E402
    BORDERLINE_REASON,
    HARD_REASONS,
    INSUFFICIENT_CONTEXT,
    REVIEW_REASONS,
    decide_from_features,
)
from vkr.detection import artificial  # noqa: E402
from vkr.structures import Decision, IntervalFeatures  # noqa: E402


def _record(
    *,
    label: str = "accept",
    reasons: tuple[str, ...] = (),
    score: float | None = 0.8,
    features: IntervalFeatures | None = None,
    legacy_score: float | None = None,
    legacy_scores_pair: tuple[float, float] = (0.0, 0.0),
    legacy_reasons_pair: tuple[str, str] = ("", ""),
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    ppg_baseline_label: str | None = None,
    version: str = "v2",
    start: int = 0,
    end: int = 80,
    fs: int = 100,
) -> intervals.IntervalRecord:
    decision = Decision(
        label=label,  # type: ignore[arg-type]
        reasons=tuple(reasons),
        score=score,
        version=version,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
    )
    return intervals.make_interval_record(
        start=start,
        end=end,
        fs=fs,
        decision_value=decision,
        features=features,
        legacy_score=legacy_score,
        reasons=tuple(reasons),
        score=score,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version,
        legacy_reasons_pair=legacy_reasons_pair,
        legacy_scores_pair=legacy_scores_pair,
        ppg_baseline_label=ppg_baseline_label,
    )


def _features(
    *,
    extra: dict | None = None,
    ppg_consistent: bool | None = None,
    local_median_rr_s: float | None = 0.8,
    rr_ratio_to_median: float | None = 1.0,
    neighbor_count: int = 2,
    longest_equal_s: float = 0.0,
    longest_near_constant_s: float = 0.0,
    low_variability_s: float = 0.0,
    saturation_fraction: float = 0.0,
    internal_candidates: int = 0,
    extra_peak_score: float | None = None,
    short_pair_sum_s: float | None = None,
    detector_disagreement: bool = False,
) -> IntervalFeatures:
    return IntervalFeatures(
        start=0,
        end=80,
        duration_s=0.8,
        longest_equal_s=longest_equal_s,
        longest_near_constant_s=longest_near_constant_s,
        low_variability_s=low_variability_s,
        saturation_fraction=saturation_fraction,
        local_median_rr_s=local_median_rr_s,
        neighbor_count=neighbor_count,
        rr_ratio_to_median=rr_ratio_to_median,
        short_pair_sum_s=short_pair_sum_s,
        detector_disagreement=detector_disagreement,
        internal_candidates=internal_candidates,
        extra_peak_score=extra_peak_score,
        ppg_consistent=ppg_consistent,
        extra=dict(extra or {}),
    )


def _decided_record(
    reasons: tuple[str, ...],
    score: float | None,
    *,
    accept_threshold: float = 0.6,
    reject_threshold: float = 0.35,
    features: IntervalFeatures | None = None,
) -> intervals.IntervalRecord:
    decision = decide_from_features(
        reasons,
        score,
        {"accept_threshold": accept_threshold, "reject_threshold": reject_threshold},
    )
    return _record(
        label=str(decision.label),
        reasons=decision.reasons,
        score=decision.score,
        features=features,
    )


# ---------------------------------------------------------------------------
# Словарь причин и форматирование
# ---------------------------------------------------------------------------


def test_reason_text_covers_all_core_and_legacy_codes():
    codes = set(HARD_REASONS) | set(REVIEW_REASONS)
    codes |= {
        BORDERLINE_REASON,
        INSUFFICIENT_CONTEXT,
        "template",
        "roughness",
        "amplitude",
        "too_few_beats",
        "incomplete",
        "pulse_delay",
        "no_rejection",
        "gap",
    }
    for code in codes:
        text = explanations.reason_text(code)
        assert text
        assert text != code, f"нет русского текста для {code}"
    assert explanations.reason_text("left_template") == (
        "левый пик: низкое сходство с шаблоном"
    )
    assert explanations.reason_text("right_amplitude") == (
        "правый пик: аномальная амплитуда комплекса"
    )
    assert explanations.reason_text("left_template+pulse_delay") == (
        "левый пик: низкое сходство с шаблоном; задержка пульса PPG"
    )
    assert explanations.reason_text("right_roughness+pulse_delay") == (
        "правый пик: высокая локальная ВЧ-составляющая; задержка пульса PPG"
    )
    assert explanations.reason_text("unknown_code") == "Причина unknown_code"
    assert explanations.reason_text("left_unknown") == "Причина left_unknown"


def test_formatting_helpers():
    assert explanations.format_threshold(0.65) == "0.65"
    assert explanations.format_threshold(0.6) == "0.60"
    assert explanations.format_threshold(None) == "—"
    assert explanations.format_score(None) == "нет оценки"
    assert explanations.format_score(0.0) == "0.0000"
    assert explanations.format_score(0.123456) == "0.1235"
    assert explanations.format_score(float("nan")) == "нет оценки"
    assert explanations.format_ms(1.6) == "1 600 мс"
    assert explanations.format_ms(0.8) == "800 мс"
    assert explanations.format_ms(None) == "нет оценки"
    assert explanations.format_value(None) == "нет оценки"
    assert explanations.format_value(0) == "0"
    assert explanations.format_value(0.0) == "0.0000"
    assert explanations.format_value(True) == "да"
    assert explanations.format_value(False) == "нет"
    assert explanations.format_value("ok") == "ok"


# ---------------------------------------------------------------------------
# v2: приоритеты, review до балла, borderline и порядок порогов
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reasons", "expected"),
    [
        (("flat", "internal_candidate"), "internal_candidate"),
        (("saturation", "flat"), "flat"),
        (("extra_peak", "near_constant"), "near_constant"),
        (("low_variability", "saturation"), "low_variability"),
        (("saturation", "extra_peak"), "saturation"),
        (("extra_peak",), "extra_peak"),
    ],
)
def test_explain_v2_hard_priority_order(reasons, expected):
    record = _record(label="reject", reasons=reasons, score=0.0)
    result = explanations.explain_v2(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.deciding == "hard"
    assert result.deciding_reason == expected
    assert result.comparison is None
    assert "не зависит от порога" in " ".join(result.grounds)
    assert "смена порога может ничего не изменить" in " ".join(result.grounds)


def test_explain_v2_hard_priority_over_review_and_near_double_note():
    record = _record(
        label="reject",
        reasons=("near_double_rr", "internal_candidate", "flat"),
        score=0.0,
        features=_features(
            extra={
                "internal_candidate_sample": 701,
                "internal_candidate_score": 0.92,
            },
            internal_candidates=1,
            rr_ratio_to_median=2.0,
        ),
    )
    result = explanations.explain_v2(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.deciding == "hard"
    assert result.deciding_reason == "internal_candidate"
    text = " ".join(result.grounds)
    assert "сама длина ещё не доказывает пропуск" in text
    assert "решающий признак" in text
    assert "Локальная медиана RR: 800 мс" in text
    assert "Внутренний кандидат: отсчёт 701" in text
    assert "реальная нулевая оценка" in text
    assert result.components_note == explanations.ORIGIN_TEXT


def test_explain_v2_review_before_score_and_none_vs_zero():
    review = _record(
        label="review",
        reasons=("near_double_rr",),
        score=0.1,
        features=_features(rr_ratio_to_median=2.0),
    )
    result = explanations.explain_v2(
        review, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.deciding == "review"
    assert result.deciding_reason == "near_double_rr"
    assert result.comparison is None
    assert "до сравнения балла" in result.headline
    assert "не сравнивался с порогами" in " ".join(result.grounds)

    zero = _record(label="review", reasons=("near_double_rr",), score=0.0)
    zero_result = explanations.explain_v2(
        zero, accept_threshold=0.6, reject_threshold=0.35
    )
    assert "реальная нулевая оценка" in " ".join(zero_result.grounds)

    missing = _record(
        label="review",
        reasons=("insufficient_context",),
        score=None,
    )
    missing_result = explanations.explain_v2(
        missing, accept_threshold=0.6, reject_threshold=0.35
    )
    assert missing_result.deciding == "review"
    assert missing_result.deciding_reason == "insufficient_context"
    assert missing_result.score_text == "нет оценки"
    assert "не то же самое, что 0.0" in " ".join(missing_result.grounds)
    assert "Недостаточно контекста для оценки" in " ".join(missing_result.grounds)


@pytest.mark.parametrize(
    ("score", "expected_label", "expected_fragment"),
    [
        (0.3499, "reject", "ниже порога отклонения 0.35"),
        (0.35, "review", "не ниже порога отклонения 0.35"),
        (0.5999, "review", "ниже порога принятия 0.60"),
        (0.60, "accept", "не ниже порога принятия 0.60"),
        (0.6001, "accept", "не ниже порога принятия 0.60"),
    ],
)
def test_explain_v2_borderline_and_threshold_boundaries(
    score, expected_label, expected_fragment
):
    record = _decided_record((), score)
    assert record.label == expected_label
    result = explanations.explain_v2(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.deciding == "score"
    assert result.comparison is not None
    assert expected_fragment in result.comparison
    if expected_label == "review":
        assert result.deciding_reason == BORDERLINE_REASON
        assert BORDERLINE_REASON in record.reasons
    else:
        assert result.deciding_reason is None


@pytest.mark.parametrize(
    ("score", "expected_label", "expected_precision"),
    [
        (0.349999, "reject", "0.349999"),
        (0.350001, "review", "0.350001"),
        (0.599999, "review", "0.599999"),
        (0.600001, "accept", "0.600001"),
    ],
)
def test_explain_v2_precision_near_threshold(score, expected_label, expected_precision):
    record = _decided_record((), score)
    assert record.label == expected_label
    result = explanations.explain_v2(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.comparison is not None
    assert expected_precision in result.comparison


def test_explain_v2_reject_threshold_above_accept_threshold():
    # Порядок проверок ядра: сначала score < reject_threshold, затем accept.
    reject_first = _decided_record((), 0.5, accept_threshold=0.4, reject_threshold=0.7)
    assert reject_first.label == "reject"
    result = explanations.explain_v2(
        reject_first, accept_threshold=0.4, reject_threshold=0.7
    )
    assert result.deciding == "score"
    assert result.comparison is not None
    assert "ниже порога отклонения 0.70" in result.comparison
    assert "Порог отклонения выше порога принятия" in " ".join(result.grounds)

    accept = _decided_record((), 0.8, accept_threshold=0.4, reject_threshold=0.7)
    assert accept.label == "accept"
    accept_result = explanations.explain_v2(
        accept, accept_threshold=0.4, reject_threshold=0.7
    )
    assert accept_result.comparison is not None
    assert "не ниже порога отклонения 0.70" in accept_result.comparison
    assert "не ниже порога принятия 0.40" in accept_result.comparison


def test_explain_v2_gap():
    record = intervals.make_interval_record(
        start=10, end=20, fs=100, version="v2", gap=True
    )
    result = explanations.explain_v2(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert result.label == "gap"
    assert result.deciding == "none"
    assert result.deciding_reason == "gap"
    assert result.score_text == "нет оценки"
    assert "разрыв" in result.headline.lower()


# ---------------------------------------------------------------------------
# v1: левый/правый/равные/нет баллов/too_few_beats
# ---------------------------------------------------------------------------


def test_explain_v1_left_right_equal_and_missing_pair():
    left = _record(
        label="reject",
        reasons=("left_template",),
        score=0.4,
        legacy_score=0.4,
        legacy_scores_pair=(0.4, 0.8),
        legacy_reasons_pair=("template", "amplitude"),
        version="legacy",
    )
    result = explanations.explain_v1(left, threshold=0.65)
    assert result.label == "reject"
    assert result.deciding_side == "left"
    assert result.min_score == pytest.approx(0.4)
    assert result.left_score == pytest.approx(0.4)
    assert result.right_score == pytest.approx(0.8)
    text = " ".join(result.grounds)
    assert "Левый пик: 0.4000; правый пик: 0.8000" in text
    assert "Меньший балл: 0.4000 (левый пик)" in text
    assert "template — низкое сходство с шаблоном" in text
    assert "amplitude — аномальная амплитуда комплекса" in text

    right = _record(
        label="reject",
        reasons=("right_roughness",),
        score=0.3,
        legacy_score=0.3,
        legacy_scores_pair=(0.9, 0.3),
        legacy_reasons_pair=("template", "roughness"),
        version="legacy",
    )
    right_result = explanations.explain_v1(right, threshold=0.65)
    assert right_result.deciding_side == "right"
    assert "правый пик" in " ".join(right_result.grounds)

    equal = _record(
        label="reject",
        reasons=("left_template",),
        score=0.5,
        legacy_score=0.5,
        legacy_scores_pair=(0.5, 0.5),
        legacy_reasons_pair=("template", "template"),
        version="legacy",
    )
    equal_result = explanations.explain_v1(equal, threshold=0.65)
    assert equal_result.deciding_side is None
    assert "Оценки краёв равны: худшая сторона не выбирается" in " ".join(
        equal_result.grounds
    )

    no_pair = _record(
        label="accept",
        score=0.7,
        legacy_score=0.7,
        legacy_scores_pair=(0.0, 0.0),
        legacy_reasons_pair=("", ""),
    )
    no_pair_result = explanations.explain_v1(no_pair, threshold=0.65)
    assert no_pair_result.left_score is None
    assert no_pair_result.right_score is None
    assert no_pair_result.min_score == pytest.approx(0.7)
    assert no_pair_result.deciding_side is None
    assert "Левый пик" not in " ".join(no_pair_result.grounds)
    assert "Балл: 0.7000" in " ".join(no_pair_result.grounds)


def test_explain_v1_too_few_beats_and_incomplete_zero_origin():
    too_few = _record(
        label="reject",
        reasons=("left_too_few_beats",),
        score=0.0,
        legacy_score=0.0,
        legacy_scores_pair=(0.0, 0.0),
        legacy_reasons_pair=("too_few_beats", "too_few_beats"),
        version="legacy",
    )
    result = explanations.explain_v1(too_few, threshold=0.65)
    assert result.label == "reject"
    assert result.min_score == 0.0
    text = " ".join(result.grounds)
    assert "too_few_beats" in text
    assert "Нулевой балл получен из-за нехватки комплексов" in text
    assert "реальная нулевая оценка" in text

    incomplete = _record(
        label="reject",
        reasons=("right_incomplete",),
        score=0.0,
        legacy_score=0.0,
        legacy_scores_pair=(0.0, 0.0),
        legacy_reasons_pair=("incomplete", "incomplete"),
        version="legacy",
    )
    incomplete_result = explanations.explain_v1(incomplete, threshold=0.65)
    assert "Пик у края или неполный комплекс" in " ".join(incomplete_result.grounds)


def test_explain_v1_threshold_equality_and_missing_score():
    at_threshold = _record(
        label="accept",
        score=0.65,
        legacy_score=0.65,
        legacy_scores_pair=(0.65, 0.9),
        legacy_reasons_pair=("template", "template"),
        version="legacy",
    )
    result = explanations.explain_v1(at_threshold, threshold=0.65)
    assert result.label == "accept"
    assert "не ниже порога 0.65" in result.headline

    missing = _record(
        label="review",
        reasons=("insufficient_context",),
        score=None,
        legacy_score=None,
        legacy_scores_pair=(0.0, 0.0),
        legacy_reasons_pair=("", ""),
    )
    missing_result = explanations.explain_v1(missing, threshold=0.65)
    assert missing_result.label == "review"
    assert missing_result.score_text == "нет оценки"
    assert "не то же самое, что 0.0" in " ".join(missing_result.grounds)


# ---------------------------------------------------------------------------
# Режимы и PPG
# ---------------------------------------------------------------------------


def test_explain_mode_all_five_modes():
    record = _record(
        label="reject",
        reasons=("internal_candidate",),
        score=0.0,
        features=_features(internal_candidates=1),
    )
    no_rejection = explanations.explain_mode(
        "no_rejection", threshold=0.6, record=record
    )
    assert no_rejection.threshold_enabled is False
    assert no_rejection.threshold is None
    assert "Порог отключён" in " ".join(no_rejection.grounds)
    assert "Фиктивный балл убран" in " ".join(no_rejection.grounds)
    assert "Без браковки" in no_rejection.chart_caption

    legacy = explanations.explain_mode("legacy", threshold=0.65, record=record)
    assert legacy.threshold_enabled is True
    assert "v1 по двум пикам" in legacy.chart_caption

    v2_ecg = explanations.explain_mode(
        "v2_ecg", threshold=0.6, record=record, reject_threshold=0.35
    )
    assert v2_ecg.threshold_enabled is True
    assert "v2 по всей ЭКГ между пиками" in v2_ecg.chart_caption
    assert "сильный кандидат" in v2_ecg.headline

    v2_ppg = explanations.explain_mode(
        "v2_ppg", threshold=0.6, record=record, reject_threshold=0.35
    )
    assert v2_ppg.threshold_enabled is True
    assert "v2 с пульсовой волной" in v2_ppg.chart_caption
    assert "Пульсовая волна" in v2_ppg.headline

    v2_auto = explanations.explain_mode(
        "v2_auto", threshold=0.6, record=record, reject_threshold=0.35
    )
    assert v2_auto.threshold_enabled is True
    assert "v2 с автоматическим выбором PPG" in v2_auto.chart_caption
    assert "v2_auto" in v2_auto.headline or "Пульсовая волна" in v2_auto.headline

    with pytest.raises(ValueError):
        explanations.explain_mode("unknown", threshold=0.6, record=record)


def test_explain_ppg_not_requested_unavailable_unchanged_changed():
    not_requested = _record(label="accept", score=0.9)
    result = explanations.explain_ppg(not_requested, mode="v2_ecg")
    assert result.requested is False
    assert "не запрашивалась" in result.headline

    unavailable = _record(
        label="accept",
        score=0.9,
        ppg_requested=True,
        ppg_available=False,
        features=_features(extra={"ppg_reason": "ppg_ok_false"}),
    )
    unavailable_result = explanations.explain_ppg(unavailable, mode="v2_ppg")
    assert unavailable_result.requested is True
    assert unavailable_result.available is False
    assert "канал отсутствует или непригоден" in unavailable_result.headline
    assert "канал PPG непригоден по проверке качества" in " ".join(
        unavailable_result.grounds
    )
    assert unavailable_result.ppg_reason == "ppg_ok_false"

    unchanged = _record(
        label="accept",
        score=0.9,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=False,
        ppg_baseline_label="accept",
        features=_features(
            ppg_consistent=True,
            extra={"ppg_reason": "ok", "ppg_missed_pulse": False},
        ),
    )
    unchanged_result = explanations.explain_ppg(unchanged, mode="v2_ppg")
    assert unchanged_result.influenced is False
    assert "итог не изменился" in unchanged_result.headline
    assert "Итог по ЭКГ (v2_ecg, тот же порог): accept; итог с PPG: accept" in (
        " ".join(unchanged_result.grounds)
    )
    assert "PPG согласована с ЭКГ" in " ".join(unchanged_result.grounds)

    changed = _record(
        label="review",
        reasons=("ppg_inconsistent",),
        score=0.5,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=True,
        ppg_baseline_label="accept",
        features=_features(
            ppg_consistent=False,
            extra={"ppg_reason": "ok", "ppg_missed_pulse": True},
        ),
    )
    changed_result = explanations.explain_ppg(changed, mode="v2_ppg")
    assert changed_result.influenced is True
    assert "accept → review" in changed_result.headline
    text = " ".join(changed_result.grounds)
    assert "Без PPG (v2_ecg, тот же порог): accept; с PPG: review" in text
    assert "PPG не согласована с ЭКГ" in text
    assert "PPG пропустила пульс" in text

    # Подпись baseline с текущего порога (record.ppg_baseline_label) важнее
    # записи карточки v2_ecg: ecg_record посчитан при конфигурационном пороге.
    ecg_record = _record(label="review", score=0.5)
    with_ecg = explanations.explain_ppg(changed, mode="v2_ppg", ecg_record=ecg_record)
    assert with_ecg.baseline_label == "accept"


def test_explain_ppg_baseline_uses_current_threshold_not_v2_card():
    """Ползунок 0.70: v2_ecg при 0.70 — review, при 0.60 — accept.

    PPG не меняет итог, поэтому baseline должен показывать итог с текущего
    порога (review), а не запись карточки v2_ecg с конфигурационного 0.60.
    """
    record = _record(
        label="review",
        score=0.65,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=False,
        ppg_baseline_label="review",
        features=_features(
            ppg_consistent=True,
            extra={"ppg_reason": "ok", "ppg_missed_pulse": False},
        ),
    )
    ecg_record = _record(label="accept", score=0.65)
    result = explanations.explain_ppg(record, mode="v2_ppg", ecg_record=ecg_record)
    assert result.baseline_label == "review"
    assert "Итог по ЭКГ (v2_ecg, тот же порог): review; итог с PPG: review" in (
        " ".join(result.grounds)
    )


def test_explain_ppg_baseline_falls_back_to_ecg_record_when_missing():
    """Без подписи с текущего порога baseline берётся из записи v2_ecg."""
    record = _record(
        label="review",
        score=0.65,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=False,
        ppg_baseline_label=None,
        features=_features(
            ppg_consistent=True,
            extra={"ppg_reason": "ok", "ppg_missed_pulse": False},
        ),
    )
    ecg_record = _record(label="accept", score=0.65)
    result = explanations.explain_ppg(record, mode="v2_ppg", ecg_record=ecg_record)
    assert result.baseline_label == "accept"


def test_explain_ppg_v2_auto_quality_gate():
    not_requested = _record(
        label="accept",
        score=0.9,
        ppg_requested=False,
        ppg_available=False,
    )
    result = explanations.explain_ppg(not_requested, mode="v2_auto")
    assert "только после проверки качества" in result.headline
    assert "В режиме v2_auto" in " ".join(result.grounds)

    requested = _record(
        label="review",
        reasons=("ppg_inconsistent",),
        score=0.5,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=True,
        ppg_baseline_label="accept",
        features=_features(ppg_consistent=False, extra={"ppg_reason": "ok"}),
    )
    requested_result = explanations.explain_ppg(requested, mode="v2_auto")
    assert "В режиме v2_auto" in " ".join(requested_result.grounds)
    assert "accept → review" in requested_result.headline


def test_ppg_baseline_label_filled_in_decide_intervals():
    fs = 100
    x, truth = artificial(fs, 30)
    rng = np.random.default_rng(0)
    ecg = x[:, 0] + 0.05 * rng.standard_normal(len(x))
    t = np.arange(len(x))
    ppg = np.zeros(len(x))
    for k, peak in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        ppg += np.exp(-0.5 * ((t - (peak + delay * fs)) / (0.05 * fs)) ** 2)
    config = {
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }
    x2 = np.column_stack([ecg, ppg])
    feature_set = intervals.compute_interval_features(
        x2, truth, fs, "v2_ppg", config, ppg_ok=True
    )
    records = intervals.decide_intervals(feature_set, "v2_ppg", 0.60, config)
    target = next(r for r in records if r.start == 690 and r.end == 770)
    assert target.ppg_available is True
    assert target.ppg_influenced is True
    assert target.ppg_baseline_label == "accept"
    assert target.label == "review"

    unavailable_set = intervals.compute_interval_features(
        x, truth, fs, "v2_ppg", config, ppg_ok=False
    )
    unavailable = intervals.decide_intervals(unavailable_set, "v2_ppg", 0.60, config)
    assert all(r.ppg_baseline_label is None for r in unavailable)


# ---------------------------------------------------------------------------
# Условие примеров, переключение пары, происхождение решения
# ---------------------------------------------------------------------------


def test_explain_condition_examples_never_blame_detector():
    deleted = SimpleNamespace(
        fs=100,
        load_start=150,
        visible_reference=np.array([620, 700, 780]),
        visible_peaks=np.array([620, 780]),
    )
    text = explanations.explain_condition("deleted_peak", deleted)
    assert text == (
        "Мы убрали один пик из списка: 850 (8.50 с). Сама ЭКГ не изменилась. "
        "Два интервала по 800 мс превратились в один длиной 1 600 мс."
    )
    assert "детектор пропустил" not in text.lower()

    three = SimpleNamespace(
        fs=100,
        load_start=0,
        visible_reference=np.array([40, 100, 160]),
        visible_peaks=np.array([40, 160]),
    )
    text2 = explanations.explain_condition("three_pulses", three)
    assert text2 == (
        "Мы убрали средний пик из списка: 100 (1.00 с). Сама ЭКГ не изменилась. "
        "Два интервала по 600 мс превратились в один длиной 1 200 мс."
    )
    assert "детектор пропустил" not in text2.lower()

    fallback = explanations.explain_condition(
        "deleted_peak",
        SimpleNamespace(
            fs=100, load_start=0, visible_reference=None, visible_peaks=None
        ),
    )
    assert "Мы убрали один пик из списка" in fallback
    assert "детектор пропустил" not in fallback.lower()


def test_explain_pair_switches_1600_to_800_and_missing_pairs():
    long_record = _record(
        label="reject",
        reasons=("near_double_rr", "internal_candidate"),
        score=0.0,
        features=_features(
            internal_candidates=1,
            rr_ratio_to_median=2.0,
            extra={"internal_candidate_sample": 701},
        ),
        start=620,
        end=780,
    )
    long_v1 = _record(
        label="accept",
        score=0.99,
        legacy_score=0.99,
        legacy_scores_pair=(0.99, 0.99),
        legacy_reasons_pair=("template", "template"),
        version="legacy",
        start=620,
        end=780,
    )
    long_v2 = _record(
        label="reject",
        reasons=("near_double_rr", "internal_candidate"),
        score=0.0,
        features=_features(internal_candidates=1, rr_ratio_to_median=2.0),
        start=620,
        end=780,
    )
    long_pair = explanations.explain_pair(
        record=long_record,
        v1_record=long_v1,
        v2_record=long_v2,
        mode="v2_ecg",
        threshold=0.6,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=1,
        count=3,
    )
    assert long_pair.index_label == "RR 2 из 3"
    assert long_pair.duration_text == "1 600 мс"
    assert long_pair.start_abs == 770
    assert long_pair.end_abs == 930
    assert long_pair.label_text == "✕ отклонён"
    assert long_pair.deciding_reason == "internal_candidate"
    assert "Отклонён" in long_pair.headline
    assert long_pair.v1 is not None and long_pair.v1.label == "accept"
    assert long_pair.v2 is not None and long_pair.v2.label == "reject"
    assert long_pair.ppg is None
    assert long_pair.v1_missing_text is None
    assert long_pair.v2_missing_text is None

    short_record = _record(
        label="accept",
        reasons=(),
        score=0.99,
        features=_features(rr_ratio_to_median=1.0),
        start=540,
        end=620,
    )
    short_v1 = _record(
        label="accept",
        score=0.99,
        legacy_score=0.99,
        legacy_scores_pair=(0.99, 0.99),
        legacy_reasons_pair=("template", "template"),
        version="legacy",
        start=540,
        end=620,
    )
    short_v2 = _record(
        label="accept",
        reasons=(),
        score=0.99,
        features=_features(rr_ratio_to_median=1.0),
        start=540,
        end=620,
    )
    short_pair = explanations.explain_pair(
        record=short_record,
        v1_record=short_v1,
        v2_record=short_v2,
        mode="v2_ecg",
        threshold=0.6,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=0,
        count=3,
    )
    assert short_pair.duration_text == "800 мс"
    assert short_pair.label_text == "✓ принят"
    assert short_pair.deciding_reason is None
    assert "Принят" in short_pair.headline
    assert "Отклонён" not in short_pair.headline

    missing = explanations.explain_pair(
        record=short_record,
        v1_record=None,
        v2_record=None,
        mode="v2_ecg",
        threshold=0.6,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=0,
        count=3,
    )
    assert missing.v1 is None
    assert missing.v2 is None
    assert missing.v1_missing_text == "нет соответствующей пары"
    assert missing.v2_missing_text == "нет соответствующей пары"


def test_explain_pair_active_mode_thresholds_and_ppg_row():
    record = _record(
        label="reject",
        reasons=("internal_candidate",),
        score=0.0,
        features=_features(internal_candidates=1),
        start=620,
        end=780,
    )
    v1 = _record(
        label="accept",
        score=0.99,
        legacy_score=0.99,
        legacy_scores_pair=(0.99, 0.99),
        legacy_reasons_pair=("template", "template"),
        version="legacy",
        start=620,
        end=780,
    )
    v2 = _record(
        label="reject",
        reasons=("internal_candidate",),
        score=0.0,
        features=_features(internal_candidates=1),
        start=620,
        end=780,
    )
    legacy_pair = explanations.explain_pair(
        record=record,
        v1_record=v1,
        v2_record=v2,
        mode="legacy",
        threshold=0.4,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=1,
        count=3,
    )
    assert legacy_pair.v1_threshold == pytest.approx(0.4)
    assert legacy_pair.v2_threshold == pytest.approx(0.6)
    assert legacy_pair.v1 is not None
    assert legacy_pair.v1.threshold == pytest.approx(0.4)
    assert legacy_pair.origin_text == explanations.V1_ORIGIN_TEXT

    v2_pair = explanations.explain_pair(
        record=record,
        v1_record=v1,
        v2_record=v2,
        mode="v2_ecg",
        threshold=0.8,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=1,
        count=3,
    )
    assert v2_pair.v1_threshold == pytest.approx(0.65)
    assert v2_pair.v2_threshold == pytest.approx(0.8)
    assert v2_pair.v2 is not None
    assert v2_pair.v2.deciding_reason == "internal_candidate"

    ppg_record = _record(
        label="review",
        reasons=("ppg_inconsistent",),
        score=0.5,
        ppg_requested=True,
        ppg_available=True,
        ppg_influenced=True,
        ppg_baseline_label="accept",
        features=_features(ppg_consistent=False, extra={"ppg_reason": "ok"}),
        start=620,
        end=780,
    )
    ppg_pair = explanations.explain_pair(
        record=ppg_record,
        v1_record=v1,
        v2_record=v2,
        mode="v2_ppg",
        threshold=0.6,
        legacy_threshold=0.65,
        v2_threshold=0.6,
        reject_threshold=0.35,
        load_start=150,
        index=1,
        count=3,
    )
    assert ppg_pair.ppg is not None
    assert ppg_pair.ppg.influenced is True
    assert ppg_pair.v1 is not None
    assert ppg_pair.v2 is not None
    assert ppg_pair.v2_threshold == pytest.approx(0.6)
    assert "Пульсовая волна" in ppg_pair.headline


def test_explain_decision_origin_minimum_components_and_no_probability():
    record = _record(
        label="reject",
        reasons=("internal_candidate",),
        score=0.0,
    )
    text = explanations.explain_decision_origin(
        record, accept_threshold=0.6, reject_threshold=0.35
    )
    assert "минимум оценок качества сигнала" in text
    assert "без вероятностного смысла" in text
    assert "Отсутствующие компоненты не восстанавливаются по догадке" in text
    assert "Жёсткая причина не зависит от порога" in text
    assert "реальная нулевая оценка" in text

    missing = _record(label="review", reasons=("insufficient_context",), score=None)
    missing_text = explanations.explain_decision_origin(
        missing, accept_threshold=0.6, reject_threshold=0.35
    )
    assert "не то же самое, что 0.0" in missing_text


# ---------------------------------------------------------------------------
# Эталон, x02, источник пиков, переходы, конфигурация
# ---------------------------------------------------------------------------


def test_explain_no_reference_and_x02():
    assert explanations.explain_no_reference() == (
        "Эталон отсутствует: точность не показывается, доступны только "
        "счётчики и сравнение решений на одних и тех же пиках."
    )
    spec = SimpleNamespace(duration_s=7200.0, n_samples=720000)
    state = SimpleNamespace(fs=100, vis_start=0, vis_end=3000)
    summary = {
        "record": {
            "count_proposed": 40,
            "count_issued": 38,
            "count_review": 0,
            "count_reject": 2,
            "count_breaks": 0,
            "coverage": 0.95,
            "mae": 12.5,
            "count_bad": 1,
        },
        "table": "results/next/20261221-audit/apnea/apnea_records.csv",
        "method": "NeuroKit2",
        "mode": "v2_ecg",
        "threshold": 0.6,
        "source": "машинные метки N (Apnea-ECG), не экспертные",
    }
    result = explanations.explain_x02(spec, state, summary)
    assert "видимый участок" in result.visible_text
    assert "0.0–30.0 с" in result.visible_text
    assert result.warning is None
    assert result.whole_record_text is not None
    assert "NeuroKit2" in result.whole_record_text
    assert "0.60" in result.whole_record_text
    assert "машинные метки N" in result.whole_record_text
    assert "Большее число отклонений не означает лучшее качество." in (
        result.whole_record_text
    )

    missing = explanations.explain_x02(spec, state, None)
    assert missing.whole_record_text is None
    assert missing.warning is not None
    assert "не найдена" in missing.warning


def test_explain_peak_source_and_transition():
    assert "заданы в примере" in explanations.explain_peak_source("passed", "passed")
    assert "сохранённого потока метода xqrs" in explanations.explain_peak_source(
        "saved_stream", "xqrs"
    )
    assert "детектором neurokit" in explanations.explain_peak_source(
        "detected", "neurokit"
    )
    assert "не определены" in explanations.explain_peak_source("none", "none")
    assert "custom" in explanations.explain_peak_source("custom", "neurokit")

    for kind in ("detector", "segment", "bounds", "noise", "record"):
        text = explanations.explain_transition(kind)
        assert "Контрольный случай сброшен" in text
        assert "свободный расчёт" in text
    for kind in ("threshold", "rejection", "mode"):
        text = explanations.explain_transition(kind)
        assert "Поток пиков и выбранная пара сохранены" in text
    unavailable = explanations.explain_transition("stream_unavailable")
    assert "Сохранённый поток пиков недоступен" in unavailable
    assert "свободный расчёт" in unavailable


def test_explain_verified_config_diff_and_reset_message():
    config = {
        "seed": 20261219,
        "rejection_mode": "v2_ecg",
        "primary_detector": "neurokit",
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.75, "reject_threshold": 0.35},
    }
    status = {
        "ok": False,
        "source": "configs/next.json",
        "reason": "нет файла frozen_config.json",
    }
    settings = {
        "mode": "legacy",
        "threshold": 0.4,
        "detector": "xqrs",
        "noise_kind": "motion",
        "noise_variant": "center",
        "noise_channel": "ecg",
        "noise_level": 0.55,
        "seed": 42,
    }
    result = explanations.explain_verified_config_diff(config, settings, status)
    assert result.ok is False
    assert result.source == "configs/next.json"
    assert result.reason == "нет файла frozen_config.json"
    text = result.text
    assert "Рабочая конфигурация не прошла проверку" in text
    assert "configs/next.json" in text
    assert "не зафиксированная рабочая конфигурация" in text
    assert "Порог: 0.40 вместо 0.75" in text
    assert "Режим: legacy вместо v2_ecg" in text
    assert "Детектор: xqrs вместо neurokit" in text
    assert "Тип помехи: motion вместо none" in text
    assert "Seed помехи: 42 вместо 20261219" in text
    assert (
        "Значение 0.75 из configs/next.json — демонстрационный порог, "
        "а не зафиксированный." in text
    )
    assert "Сброс возвращает фактические исходные настройки из этого источника." in (
        result.reset_text
    )

    same = explanations.explain_verified_config_diff(
        config,
        {
            "mode": "v2_ecg",
            "threshold": 0.75,
            "detector": "neurokit",
            "noise_kind": "none",
            "noise_variant": "control",
            "noise_channel": "ecg",
            "noise_level": 0.25,
            "seed": 20261219,
        },
        {"ok": True, "source": "frozen_config.json", "reason": None},
    )
    assert same.ok is True
    assert same.differences == ()
    assert "Отличий от исходных настроек нет" in same.text
    assert "демонстрационный порог" not in same.text

    reset_demo = explanations.reset_message(status, config)
    assert "Восстановлены демонстрационные настройки" in reset_demo
    assert "источник: configs/next.json" in reset_demo
    assert "не зафиксированная рабочая конфигурация" in reset_demo
    assert "порог 0.75" in reset_demo

    reset_frozen = explanations.reset_message(
        {"ok": True, "source": "frozen_config.json"}, config
    )
    assert "Восстановлены зафиксированные параметры (frozen_config.json)" in (
        reset_frozen
    )
    assert "порог 0.75" in reset_frozen
