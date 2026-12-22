"""Проверки единого расчёта видимых RR без Streamlit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from app import analysis, intervals  # noqa: E402
from vkr.detection import artificial  # noqa: E402


def _make_input(
    *,
    fs: int = 100,
    seconds: int = 30,
    vis_start: int = 0,
    vis_end: int | None = None,
    reference_full: np.ndarray | None = None,
    noisy: bool = False,
) -> analysis.AnalysisInput:
    x, truth = artificial(fs, seconds)
    if noisy:
        rng = np.random.default_rng(0)
        x = x + 0.05 * rng.standard_normal(x.shape)
    n = len(x)
    if vis_end is None:
        vis_end = n
    peaks = truth.copy()
    return analysis.AnalysisInput(
        x=x,
        y=x.copy(),
        fs=fs,
        load_start=0,
        load_end=n,
        vis_start=vis_start,
        vis_end=vis_end,
        peaks=peaks,
        other_peaks=None,
        reference_peaks=truth.copy(),
        reference_full=truth.copy() if reference_full is None else reference_full,
        source_label="известные синтетические пики",
        messages=[],
        noise_key="test",
        control_case=None,
        use_passed_peaks=True,
        peak_source="passed",
        peak_source_label="Переданные пики (заданы в примере)",
        detector="passed",
        requested_detector="neurokit",
        details=[],
        n_samples=n,
    )


def test_visible_slice_and_reference_complete():
    records = [
        intervals.make_interval_record(start=9, end=20, fs=100, version="v2"),
        intervals.make_interval_record(start=10, end=29, fs=100, version="v2"),
        intervals.make_interval_record(start=10, end=30, fs=100, version="v2"),
    ]
    visible = analysis.visible_slice(records, 10, 30)
    assert [(r.start, r.end) for r in visible] == [(10, 29)]

    assert analysis.reference_complete(np.array([10, 20, 29]), 10, 30) is True
    assert analysis.reference_complete(np.array([9, 20]), 10, 30) is False
    assert analysis.reference_complete(np.array([10, 30]), 10, 30) is False
    assert analysis.reference_complete(None, 10, 30) is False
    assert analysis.reference_complete(np.array([], dtype=int), 10, 30) is False


def test_find_pair_matches_both_coordinates_and_never_nearest():
    records = [
        intervals.make_interval_record(start=10, end=20, fs=100, version="v2"),
        intervals.make_interval_record(start=10, end=25, fs=100, version="v2"),
    ]
    found = analysis.find_pair(records, 10, 20)
    assert found is not None
    assert (found.start, found.end) == (10, 20)
    assert analysis.find_pair(records, 10, 21) is None
    assert analysis.find_pair(records, 11, 20) is None


def test_analyze_reuses_feature_set_for_v2_ecg(monkeypatch):
    inp = _make_input()
    config = {
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }
    calls: list[str] = []
    original = analysis.compute_interval_features

    def counting(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(analysis, "compute_interval_features", counting)
    result = analysis.analyze(inp, mode="v2_ecg", threshold=0.6, config=config)
    assert calls == ["v2_ecg", "legacy"]
    assert result.records is result.v2_records
    assert result.counts == result.v2_counts
    assert result.metrics == result.v2_metrics
    assert result.visible_records
    assert result.reference_complete is True


def test_analyze_threshold_change_does_not_recompute_features():
    inp = _make_input(noisy=True)
    config = {
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }
    intervals.clear_feature_cache()
    low = analysis.analyze(inp, mode="v2_ecg", threshold=0.6, config=config)
    stats_low = intervals.feature_cache_stats()
    high = analysis.analyze(inp, mode="v2_ecg", threshold=0.95, config=config)
    stats_high = intervals.feature_cache_stats()
    assert stats_high["feature_miss"] == stats_low["feature_miss"]
    assert stats_high["feature_hit"] > stats_low["feature_hit"]
    assert [r.label for r in low.visible_records] != [
        r.label for r in high.visible_records
    ]


def test_analyze_visible_records_and_metrics_on_partial_window():
    inp = _make_input(vis_start=500, vis_end=1500)
    config = {
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }
    result = analysis.analyze(inp, mode="v2_ecg", threshold=0.6, config=config)
    assert result.reference_complete is False
    assert result.metrics is not None
    assert result.metrics["counts"]["complete"] is False
    assert result.metrics["metrics"]["wrong"]["value"] is None
    assert all(
        record.start >= 500 and record.end < 1500 for record in result.visible_records
    )
    assert result.counts["proposed"] == len(result.visible_records)
