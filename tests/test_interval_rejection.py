"""Тесты браковщика RR-интервалов v2."""

from __future__ import annotations

import csv
import gzip
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from vkr import data
from vkr.detection import artificial, intervals
from vkr.evaluation import evaluate
from vkr.interval_rejection import assess_intervals
from vkr.structures import IntervalResult

ROOT = Path(__file__).resolve().parents[1]
C2 = json.loads((ROOT / "configs/v2.json").read_text())
ACCEPT = C2["rejection_v2"]["accept_threshold"]
REJECT = C2["rejection_v2"]["reject_threshold"]


def make_ecg(fs: int, seconds: int, peaks: np.ndarray) -> np.ndarray:
    t = np.arange(fs * seconds)
    y = 0.02 * np.sin(t / fs * 2)
    for p in peaks:
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2)
    return y[:, None]


def make_ppg(fs: int, n: int, peaks: np.ndarray, delay_s: float = 0.25) -> np.ndarray:
    t = np.arange(n)
    y = np.zeros(n)
    for p in peaks:
        y += np.exp(-0.5 * ((t - (p + delay_s * fs)) / (0.05 * fs)) ** 2)
    return y


def by_interval(results: list[IntervalResult]) -> dict[tuple[int, int], IntervalResult]:
    return {(r.start, r.end): r for r in results}


def make_three_pulse_ecg(fs: int) -> np.ndarray:
    """Две секунды ЭКГ из трёх гауссовых импульсов 0.4, 1.0 и 1.6 с."""
    t = np.arange(2 * fs)
    y = np.zeros(len(t))
    for center in (0.4, 1.0, 1.6):
        y += np.exp(-0.5 * ((t - center * fs) / (0.022 * fs)) ** 2)
    return y[:, None]


@pytest.mark.parametrize("fs", [100, 125])
def test_missing_legacy_score_is_not_accept(fs):
    """Регрессия: отсутствие legacy_score не должно давать accept с баллом 1.0."""
    x = make_three_pulse_ecg(fs)
    peaks = np.array([int(round(0.4 * fs)), int(round(1.6 * fs))])
    results = assess_intervals(x, peaks, fs, C2, other_peaks=None, ppg_ok=False)
    assert len(results) == 1
    r = results[0]
    assert r.duration_s == pytest.approx(1.2)
    assert r.legacy_score is None
    assert r.decision.label == "review"
    assert r.decision.score is None
    assert "insufficient_context" in r.decision.reasons


def test_features_flat_near_constant_saturation():
    fs = 100
    peaks = np.array([100, 300, 500, 700, 900])
    x = make_ecg(fs, 10, peaks)

    flat = x.copy()
    flat[150:260, 0] = 0.5
    res = by_interval(assess_intervals(flat, peaks, fs, C2))
    r = res[(100, 300)]
    assert r.features.longest_equal_s >= 1.0
    assert r.features.longest_equal_fraction >= 0.5
    assert r.decision.label == "reject"
    assert "flat" in r.decision.reasons

    near = x.copy()
    rng = np.random.default_rng(0)
    near[150:250, 0] = 0.5 + rng.normal(0, 0.001, 100)
    res = by_interval(assess_intervals(near, peaks, fs, C2))
    r = res[(100, 300)]
    assert r.features.longest_near_constant_s >= 1.0
    assert r.features.low_variability_s >= 1.0
    assert r.decision.label == "reject"
    assert "near_constant" in r.decision.reasons
    assert "low_variability" in r.decision.reasons

    sat = x.copy()
    lo, hi = float(x[:, 0].min()), float(x[:, 0].max())
    block = np.empty(100)
    block[:40] = lo
    block[40:80] = hi
    block[80:] = lo
    sat[150:250, 0] = block
    res = by_interval(assess_intervals(sat, peaks, fs, C2))
    r = res[(100, 300)]
    assert r.features.saturation_fraction > 0.2
    assert r.features.extra["saturation_duration_s"] >= 0.3
    assert r.decision.label == "reject"
    assert "saturation" in r.decision.reasons


def test_pair_of_equal_samples_does_not_reject():
    fs = 100
    x, truth = artificial(fs, 30)
    x = x.copy()
    p = int(truth[10])
    x[p + 10, 0] = x[p + 11, 0]
    results = assess_intervals(x, truth, fs, C2)
    r = results[10]
    assert r.features.longest_equal_s < 0.5
    assert r.decision.label == "accept"


def test_neighbors_median_and_deficit():
    fs = 100
    peaks = np.arange(100, 2500, 80)
    x = make_ecg(fs, 30, peaks)
    results = assess_intervals(x, peaks, fs, C2)
    r = results[10]
    assert r.features.neighbor_count == 10
    assert r.features.local_median_rr_s == pytest.approx(0.8)
    assert r.features.local_mad_rr_s == pytest.approx(0.0)
    assert r.features.rr_ratio_to_median == pytest.approx(1.0)
    assert not r.features.near_double_rr
    assert r.decision.label == "accept"

    short = make_ecg(fs, 3, np.array([50, 130]))
    res = assess_intervals(short, np.array([50, 130]), fs, C2)
    assert len(res) == 1
    assert res[0].features.neighbor_count == 0
    assert res[0].features.extra["neighbor_deficit"] is True
    assert res[0].features.local_median_rr_s is None
    # Короткий сегмент: legacy_score отсутствует, поэтому не accept, а review.
    assert res[0].legacy_score is None
    assert res[0].decision.label == "review"
    assert res[0].decision.score is None
    assert "insufficient_context" in res[0].decision.reasons

    long_short = make_ecg(fs, 4, np.array([50, 210]))
    res = assess_intervals(long_short, np.array([50, 210]), fs, C2)
    assert res[0].features.extra["neighbor_deficit"] is True
    assert res[0].decision.label == "review"
    assert "neighbor_deficit" in res[0].decision.reasons


def test_near_double_and_short_pair_sum():
    fs = 100
    peaks = np.array([100, 200, 300, 400, 500, 600, 700, 770, 840, 1000, 1100, 1200])
    x = make_ecg(fs, 15, peaks)
    results = assess_intervals(x, peaks, fs, C2)
    long_r = results[8]
    assert long_r.start == 840 and long_r.end == 1000
    assert long_r.features.rr_ratio_to_median == pytest.approx(1.6, abs=0.05)
    assert long_r.features.near_double_rr
    assert long_r.features.short_pair_sum_s is not None
    assert long_r.decision.label == "review"
    assert "near_double_rr" in long_r.decision.reasons
    assert "short_pair_sum" in long_r.decision.reasons
    assert long_r.decision.score < ACCEPT


def test_internal_candidate_deleted_peak():
    for fs in (100, 125):
        x, truth = artificial(fs, 30)
        proposals = np.delete(truth, 10)
        results = assess_intervals(x, proposals, fs, C2)
        assert results[8].decision.label == "accept"
        assert results[9].decision.label == "reject"
        assert "internal_candidate" in results[9].decision.reasons
        assert results[9].features.internal_candidates >= 1
        assert results[10].decision.label == "accept"


def test_no_invented_candidate_for_clean_pause():
    for fs in (100, 125):
        x, truth = artificial(fs, 30)
        peaks = list(truth[:11])
        nxt = int(truth[10] + 1.6 * fs)
        while nxt < fs * 30 - fs // 4:
            peaks.append(nxt)
            nxt += int(0.8 * fs)
        peaks_arr = np.array(peaks)
        x = make_ecg(fs, 30, peaks_arr)
        results = assess_intervals(x, peaks_arr, fs, C2)
        r = results[10]
        assert r.features.internal_candidates == 0
        assert r.decision.label == "review"
        assert "near_double_rr" in r.decision.reasons
        assert "internal_candidate" not in r.decision.reasons


def test_extra_peak_inserted():
    for fs in (100, 125):
        x, truth = artificial(fs, 30)
        false = int(truth[10] + 0.4 * fs)
        proposals = np.insert(truth, 11, false)
        results = assess_intervals(x, proposals, fs, C2)
        for i in (10, 11):
            assert results[i].decision.label == "reject"
            assert "extra_peak" in results[i].decision.reasons
            assert results[i].features.extra_peak_score is not None
        assert results[9].decision.label == "accept"
        assert results[12].decision.label == "accept"


def test_ppg_fallback_and_consistency():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = make_ppg(fs, len(x), truth)
    x2 = np.column_stack([x[:, 0], ppg])

    good = assess_intervals(x2, truth, fs, C2, ppg_ok=True)
    assert all(r.ppg_available for r in good)
    assert all(r.features.ppg_consistent is True for r in good)
    assert all(r.decision.label == "accept" for r in good)

    off = assess_intervals(x2, truth, fs, C2, ppg_ok=False)
    assert all(not r.ppg_available for r in off)
    assert all(r.features.ppg_consistent is None for r in off)
    assert all(r.decision.label == "accept" for r in off)

    bad = np.column_stack([x[:, 0], np.ones(len(x))])
    fallback = assess_intervals(bad, truth, fs, C2, ppg_ok=True)
    assert all(not r.ppg_available for r in fallback)
    assert all(r.decision.label == "accept" for r in fallback)

    shifted = np.zeros(len(x))
    for k, p in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        shifted += np.exp(
            -0.5 * ((np.arange(len(x)) - (p + delay * fs)) / (0.05 * fs)) ** 2
        )
    x3 = np.column_stack([x[:, 0], shifted])
    inconsistent = assess_intervals(x3, truth, fs, C2, ppg_ok=True)
    for i in range(4, 10):
        assert inconsistent[i].decision.label == "review"
        assert "ppg_inconsistent" in inconsistent[i].decision.reasons
        assert inconsistent[i].features.ppg_consistent is False

    proposals = np.delete(truth, 10)
    missed = assess_intervals(x2, proposals, fs, C2, ppg_ok=True)
    assert missed[9].decision.label == "reject"
    assert missed[9].features.extra["ppg_missed_pulse"] is True


def test_accept_reject_review_scores_and_fields():
    fs = 100
    x, truth = artificial(fs, 30)
    proposals = np.delete(truth, 10)
    results = assess_intervals(x, proposals, fs, C2)
    for r in results:
        assert r.version == "v2"
        assert r.decision.version == "v2"
        assert r.decision.label in ("accept", "reject", "review")
        assert r.decision.score is not None
        assert 0.0 <= r.decision.score <= 1.0
        assert isinstance(r.decision.reasons, tuple)
        assert isinstance(r.ppg_available, bool)
        if r.decision.label == "accept":
            assert r.decision.score >= ACCEPT
        if r.decision.label == "reject":
            assert r.decision.score <= REJECT
        if r.decision.label == "review":
            assert r.decision.score < ACCEPT
    assert results[9].legacy_score is not None
    assert results[9].legacy_score >= ACCEPT


def test_window_boundary_independence():
    fs = 100
    x, truth = artificial(fs, 30)
    full = assess_intervals(x, truth, fs, C2)
    a = max(0, int(truth[10]) - 5 * fs)
    b = min(len(x), int(truth[11]) + 5 * fs)
    crop = x[a:b]
    peaks = truth[(truth >= a) & (truth < b)] - a
    cropped = assess_intervals(crop, peaks, fs, C2)
    idx = int(
        np.flatnonzero((peaks[:-1] == truth[10] - a) & (peaks[1:] == truth[11] - a))[0]
    )
    assert full[10].decision.label == cropped[idx].decision.label
    assert full[10].decision.reasons == cropped[idx].decision.reasons
    assert full[10].decision.score == pytest.approx(
        cropped[idx].decision.score, abs=0.01
    )

    flat = x.copy()
    flat[int(truth[10]) + 10 : int(truth[10]) + 60, 0] = 0.5
    full_flat = assess_intervals(flat, truth, fs, C2)
    crop_flat = assess_intervals(flat[a:b], peaks, fs, C2)
    assert full_flat[10].decision.label == "reject"
    assert crop_flat[idx].decision.label == "reject"
    assert "flat" in crop_flat[idx].decision.reasons


def test_no_leakage_of_reference_or_id():
    params = inspect.signature(assess_intervals).parameters
    assert set(params) == {
        "x",
        "peaks",
        "fs",
        "config",
        "other_peaks",
        "breaks",
        "ppg_ok",
    }
    x, truth = artificial(100, 30)
    with pytest.raises(TypeError):
        assess_intervals(x, truth, 100, C2, truth=truth)  # type: ignore[call-arg]
    first = assess_intervals(x, truth, 100, C2)
    second = assess_intervals(x, truth, 100, C2)
    assert [r.decision for r in first] == [r.decision for r in second]


def test_nan_and_breaks():
    fs = 100
    x, truth = artificial(fs, 30)
    broken = x.copy()
    broken[int(truth[5]) + 1, 0] = np.nan
    results = assess_intervals(broken, truth, fs, C2)
    keys = {(r.start, r.end) for r in results}
    assert (int(truth[5]), int(truth[6])) not in keys
    assert len(results) == len(truth) - 2
    r4 = by_interval(results)[(int(truth[4]), int(truth[5]))]
    assert r4.features.neighbor_count <= 4

    breaks = [int(truth[5]) + 1]
    results_b = assess_intervals(x, truth, fs, C2, breaks=breaks)
    keys_b = {(r.start, r.end) for r in results_b}
    assert (int(truth[5]), int(truth[6])) not in keys_b
    assert len(results_b) == len(truth) - 2

    mask = np.zeros(len(x), dtype=bool)
    mask[int(truth[5]) + 1] = True
    results_m = assess_intervals(x, truth, fs, C2, breaks=mask)
    assert {(r.start, r.end) for r in results_m} == keys_b


def test_short_blocks():
    fs = 100
    x = make_ecg(fs, 3, np.array([50, 130]))
    res = assess_intervals(x, np.array([50, 130]), fs, C2)
    assert len(res) == 1
    assert res[0].legacy_score is None
    assert res[0].decision.label == "review"
    assert res[0].decision.score is None
    assert "insufficient_context" in res[0].decision.reasons

    x_long = make_ecg(fs, 4, np.array([50, 210]))
    res_long = assess_intervals(x_long, np.array([50, 210]), fs, C2)
    assert res_long[0].decision.label == "review"
    assert "neighbor_deficit" in res_long[0].decision.reasons
    assert res_long[0].decision.score is None

    x3 = make_ecg(fs, 4, np.array([50, 130, 210]))
    res3 = assess_intervals(x3, np.array([50, 130, 210]), fs, C2)
    assert all(r.features.neighbor_count == 1 for r in res3)
    assert all(r.legacy_score is not None for r in res3)
    assert all(r.decision.label == "accept" for r in res3)


def test_insufficient_context_keeps_hard_reject_priority():
    for fs in (100, 125):
        x = make_three_pulse_ecg(fs)
        peaks = np.array([int(round(0.4 * fs)), int(round(1.6 * fs))])
        flat = x.copy()
        flat[int(0.5 * fs) : int(1.5 * fs), 0] = 0.5
        results = assess_intervals(flat, peaks, fs, C2, other_peaks=None, ppg_ok=False)
        assert len(results) == 1
        r = results[0]
        assert r.legacy_score is None
        assert r.decision.score is None
        assert r.decision.label == "reject"
        assert "flat" in r.decision.reasons
        assert "insufficient_context" in r.decision.reasons


def test_paired_control_long_rr_with_normal_neighbors():
    fs = 100
    peaks = np.array(
        [100, 180, 260, 340, 420, 500, 580, 660, 740, 900, 980, 1060, 1140, 1220]
    )
    x = make_ecg(fs, 15, peaks)
    results = assess_intervals(x, peaks, fs, C2)
    long_r = results[8]
    assert long_r.start == 740 and long_r.end == 900
    assert long_r.duration_s == pytest.approx(1.6)
    assert long_r.features.near_double_rr
    assert long_r.decision.label == "review"
    assert "near_double_rr" in long_r.decision.reasons
    assert "internal_candidate" not in long_r.decision.reasons
    for idx in (7, 9):
        assert results[idx].duration_s == pytest.approx(0.8)
        assert results[idx].decision.label == "accept"
        assert results[idx].decision.reasons == ()


def test_block_edge_and_insufficient_context():
    fs = 100
    x, truth = artificial(fs, 30)
    off = int(truth[0] - int(0.05 * fs))
    end = int(truth[-1] + int(0.05 * fs) + 1)
    pe = truth - off
    results = assess_intervals(x[off:end], pe, fs, C2)
    assert results[0].decision.label == "review"
    assert "edge_peak" in results[0].decision.reasons
    assert results[0].decision.score is None
    assert "insufficient_context" in results[0].decision.reasons
    assert results[-1].decision.label == "review"
    assert "edge_peak" in results[-1].decision.reasons
    assert all(r.decision.label == "accept" for r in results[1:-1])


def test_blocks_v2_no_duplicates_and_fields(tmp_path, monkeypatch):
    from vkr import experiment

    fs = 100
    x, _ = artificial(fs, 30)
    s = dict(
        patient="model",
        record="model",
        segment="model100",
        fs=fs,
        n=len(x),
        offset=0,
        path="dummy",
    )
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: x[a:b])
    rows = experiment.blocks((s, C2, tmp_path, "v2"))
    assert len(rows) == 1
    with gzip.open(tmp_path / "dummy.csv.gz", "rt") as f:
        reader = csv.reader(f)
        header = next(reader)
        data_rows = list(reader)
    assert header[:5] == ["method", "sample", "rr_ms", "score", "decision"]
    assert "version" in header and "features" in header
    seen = set()
    for row in data_rows:
        key = (row[0], row[1])
        assert key not in seen
        seen.add(key)
        if row[2]:
            assert row[4] in ("accept", "reject", "review")
            assert row[8] == "v2"
            assert row[9] in ("True", "False")
            assert json.loads(row[6])


def test_evaluate_review_not_issued():
    ref = np.array([0, 100, 200, 300])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(301), 100)
    score = np.array([0.9, 0.5, 0.9])
    labels = np.array(["accept", "review", "accept"], dtype=object)
    rows = evaluate(ref, pred, 100, ix, rr, score, C2, True, labels=labels)
    main = [r for r in rows if r["cut"] == C2["rejection_v2"]["accept_threshold"]][0]
    assert main["accepted"] == 2
    assert main["review"] == 1
    assert main["review_share"] == pytest.approx(1 / 3)


def test_validate_results_missing_score():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "validate_results", ROOT / "scripts/validate_results.py"
    )
    assert spec is not None and spec.loader is not None
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)
    vr.check_v2_decision("review", None, 0.75, 0.35, "x", "insufficient_context")
    vr.check_v2_decision("reject", None, 0.75, 0.35, "x", "flat|insufficient_context")
    with pytest.raises(ValueError):
        vr.check_v2_decision("accept", None, 0.75, 0.35, "x", "insufficient_context")
    with pytest.raises(ValueError):
        vr.check_v2_decision("review", None, 0.75, 0.35, "x", "")


def test_validate_results_v2(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "validate_results", ROOT / "scripts/validate_results.py"
    )
    assert spec is not None and spec.loader is not None
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        data.set_paths(tmp_path)
        data.T.mkdir(parents=True)
        (data.T / "pilot.json").write_text(json.dumps(C2))
        base = dict(
            id="s_0",
            kind="control",
            target="none",
            level=0,
            method="xqrs",
            fs=100,
        )
        with (data.T / "pilot_peaks.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=list(base) + ["sample", "relative_samples"]
            )
            w.writeheader()
            w.writerow(dict(base, sample=0, relative_samples="0 80"))
        with (data.T / "pilot_rr.csv").open("w", newline="") as f:
            fields = list(base) + [
                "end",
                "rr_ms",
                "score",
                "decision",
                "reasons",
                "features",
                "legacy_score",
                "version",
                "ppg_available",
            ]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(
                dict(
                    base,
                    end=80,
                    rr_ms=800,
                    score=0.9,
                    decision="accept",
                    reasons="",
                    features="{}",
                    legacy_score=0.9,
                    version="v2",
                    ppg_available=False,
                )
            )
        with (data.T / "pilot_metrics.csv").open("w", newline="") as f:
            fields = list(base) + [
                "cut",
                "proposed",
                "accepted",
                "matched",
                "reference",
                "review",
            ]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(
                dict(
                    base,
                    cut=ACCEPT,
                    proposed=1,
                    accepted=1,
                    matched=1,
                    reference=1,
                    review=0,
                )
            )
        with (data.T / "pilot_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["group", "split"])
            w.writeheader()
            w.writerow(dict(group="g", split="dev"))
        with (data.T / "batch_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["segment", "group", "split"])
            w.writeheader()
            w.writerow(dict(segment="s", group="g", split="dev"))
        with (data.T / "segments.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["segment", "offset", "fs"])
            w.writeheader()
            w.writerow(dict(segment="s", offset=0, fs=100))
        (data.T / "batch").mkdir()
        with gzip.open(data.T / "batch/s.csv.gz", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "method",
                    "sample",
                    "rr_ms",
                    "score",
                    "decision",
                    "reasons",
                    "features",
                    "legacy_score",
                    "version",
                    "ppg_available",
                ]
            )
            w.writerow(["xqrs", 0, "", "", "start_or_gap", "", "", "", "", ""])
            w.writerow(
                [
                    "xqrs",
                    80,
                    800,
                    0.9,
                    "accept",
                    "",
                    "{}",
                    0.9,
                    "v2",
                    False,
                ]
            )
        vr.validate("pilot")
        vr.validate_streams()
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old
