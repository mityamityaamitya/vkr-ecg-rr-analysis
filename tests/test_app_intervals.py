"""Проверки модуля признаков и решений RR-интервалов без Streamlit."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from app import intervals  # noqa: E402
from vkr.detection import artificial  # noqa: E402


def _ppg_fixture() -> tuple[np.ndarray, np.ndarray, int, dict]:
    """ЭКГ с искусственной PPG, где задержка части импульсов сдвинута.

    На таком участке v2_ppg добавляет причину ``ppg_inconsistent``: при
    пороге 0.60 решение меняется с accept на review, а при 0.95 базовое
    решение ЭКГ уже review, поэтому метка не меняется.
    """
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
    return np.column_stack([ecg, ppg]), truth, fs, config


def test_make_feature_record_and_interval_record_handle_gap_in_one_place():
    feature = intervals.make_feature_record(
        start=10, end=20, fs=100, version="v2", gap=True
    )
    assert feature.gap is True
    assert feature.duration_s == pytest.approx(0.1)
    assert feature.features is None
    assert feature.legacy_score is None
    assert feature.base_reasons == ("gap",)
    assert feature.score is None
    assert feature.ppg_requested is False
    assert feature.ppg_available is False
    assert feature.ppg_influenced is False

    record = intervals.make_interval_record(
        start=10, end=20, fs=100, version="v2", gap=True
    )
    assert record.gap is True
    assert record.label == "gap"
    assert record.decision is None
    assert record.reasons == ("gap",)
    assert record.score is None
    assert record.ppg_influenced is False


def test_legacy_keeps_both_endpoint_scores_and_reasons():
    fs = 100
    x, truth = artificial(fs, 30)
    config = {"threshold": 0.65}
    feature_set = intervals.compute_interval_features(
        x, truth, fs, "legacy", config, ppg_ok=False
    )
    assert feature_set.records
    for item in feature_set.records:
        assert item.gap is False
        assert len(item.legacy_scores_pair) == 2
        assert item.legacy_score == pytest.approx(min(item.legacy_scores_pair))
        assert len(item.legacy_reasons_pair) == 2
        assert all(item.legacy_reasons_pair)

    records = intervals.decide_intervals(feature_set, "legacy", 0.65, config)
    for feature, record in zip(feature_set.records, records):
        assert record.legacy_scores_pair == feature.legacy_scores_pair
        assert record.legacy_reasons_pair == feature.legacy_reasons_pair
        assert record.legacy_score == feature.legacy_score


def test_decide_intervals_ppg_influenced_transitions_both_ways_without_mutation():
    x, truth, fs, config = _ppg_fixture()
    feature_set = intervals.compute_interval_features(
        x, truth, fs, "v2_ppg", config, ppg_ok=True
    )
    snapshot = copy.deepcopy(feature_set)
    extras_before = [
        copy.deepcopy(item.features.extra) if item.features is not None else None
        for item in feature_set.records
    ]

    def target_record(threshold: float) -> intervals.IntervalRecord:
        records = intervals.decide_intervals(feature_set, "v2_ppg", threshold, config)
        for record in records:
            assert record.decision is not None
            assert record.decision.ppg_influenced == record.ppg_influenced
        return next(
            record for record in records if record.start == 690 and record.end == 770
        )

    # 0.60: ЭКГ приняла бы интервал, PPG переводит его в review.
    changed = target_record(0.60)
    assert changed.label == "review"
    assert changed.ppg_influenced is True
    assert changed.decision is not None
    assert changed.decision.ppg_influenced is True

    # 0.95: ЭКГ сама уходит в review, метка не меняется — флаг сбрасывается.
    unchanged = target_record(0.95)
    assert unchanged.label == "review"
    assert unchanged.ppg_influenced is False
    assert unchanged.decision is not None
    assert unchanged.decision.ppg_influenced is False

    # Обратный переход False → True при возврате порога.
    changed_again = target_record(0.60)
    assert changed_again.ppg_influenced is True
    assert changed_again.decision is not None
    assert changed_again.decision.ppg_influenced is True

    # Кэшированные признаки и extra не мутируют.
    assert feature_set == snapshot
    extras_after = [
        copy.deepcopy(item.features.extra) if item.features is not None else None
        for item in feature_set.records
    ]
    assert extras_after == extras_before


def test_decide_intervals_ppg_influenced_false_when_ppg_unavailable():
    fs = 100
    x, truth = artificial(fs, 30)
    config = {
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }
    feature_set = intervals.compute_interval_features(
        x, truth, fs, "v2_ppg", config, ppg_ok=False
    )
    records = intervals.decide_intervals(feature_set, "v2_ppg", 0.6, config)
    assert records
    assert all(record.ppg_available is False for record in records)
    assert all(record.ppg_influenced is False for record in records)
    assert all(
        record.decision is not None and record.decision.ppg_influenced is False
        for record in records
    )
