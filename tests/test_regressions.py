"""Регрессионные тесты этапа P0: фиксируют сбои legacy-браковщика.

Тесты на длинных записях используют сохранённые потоки пиков и читают
исходный блок с контекстом, без повторной детекции. Синтетические аналоги
автономны и проверяют поведение legacy на artificial(100/125, 30).
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from vkr.data import header, read
from vkr.detection import artificial
from vkr.interval_rejection import assess_intervals
from vkr.rejection import assess, decision

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
TABLES = ROOT / "results/tables"
CONFIG = json.loads((ROOT / "configs/base.json").read_text())
V2_CONFIG = json.loads((ROOT / "configs/v2.json").read_text())
THRESHOLD = float(CONFIG["threshold"])

LONG_CASES = [
    {
        "segment": "3346682_0003",
        "method": "xqrs",
        "start": 5216,
        "end": 14673,
        "offset": 3375,
        "fs": 125,
        "path": DATA / "mimic3wdb-matched/p00/p000109/3346682_0003",
        "channels": ["II", "PLETH"],
        "expected_rr_s": 75.656,
        "min_flat_s": 70.0,
        "min_second_proposals": 0,
    },
    {
        "segment": "3034224_0060",
        "method": "neurokit",
        "start": 41875545,
        "end": 41890206,
        "offset": 38950625,
        "fs": 125,
        "path": DATA / "mimic3wdb-matched/p00/p000109/3034224_0060",
        "channels": ["II", "PLETH"],
        "expected_rr_s": 117.288,
        "min_flat_s": 0.0,
        "min_second_proposals": 100,
    },
    {
        "segment": "x30",
        "method": "neurokit",
        "start": 3160634,
        "end": 3165246,
        "offset": 0,
        "fs": 100,
        "path": DATA / "apnea-ecg/x30",
        "channels": ["ECG"],
        "expected_rr_s": 46.120,
        "min_flat_s": 30.0,
        "min_second_proposals": 0,
    },
]


def load_stream(segment: str) -> list[dict]:
    path = TABLES / "batch" / f"{segment}.csv.gz"
    if not path.exists():
        pytest.skip(f"нет сохранённого потока {path}")
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def longest_identical_run(y: np.ndarray) -> tuple[int, int]:
    if len(y) == 0:
        return 0, 0
    change = np.r_[True, y[1:] != y[:-1]]
    starts = np.flatnonzero(change)
    lengths = np.diff(np.r_[starts, len(y)])
    k = int(lengths.argmax())
    return int(lengths[k]), int(starts[k])


def long_case_inputs(case: dict) -> dict:
    """Вход и решение legacy для длинного случая на сохранённых пиках."""
    if not case["path"].with_suffix(".hea").exists():
        pytest.skip(f"нет локальной записи {case['path']}")
    stream = load_stream(case["segment"])
    rows = [row for row in stream if row["method"] == case["method"]]
    samples = np.array([int(row["sample"]) for row in rows])
    end_idx = int(np.flatnonzero(samples == case["end"])[0])
    row = rows[end_idx]
    prev_row = rows[end_idx - 1]
    assert int(prev_row["sample"]) == case["start"]
    assert float(row["rr_ms"]) == pytest.approx(case["expected_rr_s"] * 1000)
    assert row["decision"] == "accept"

    fs = case["fs"]
    offset = case["offset"]
    _, n, _ = header(case["path"])
    w = fs * CONFIG["seconds"]
    r0 = case["start"] - offset
    r1 = case["end"] - offset
    block_start = (r1 // (20 * w)) * (20 * w)
    block_stop = min(n, block_start + 20 * w)
    a = max(0, block_start - CONFIG["context_s"] * fs)
    b = min(n, block_stop + CONFIG["context_s"] * fs)
    x = read(case["path"], a, b, case["channels"])

    saved = samples - offset
    saved_block = saved[(saved >= block_start) & (saved < block_stop)]
    peaks = saved_block - a
    prev = saved[saved < block_start]
    if len(prev) and prev[-1] >= a:
        peaks = np.r_[prev[-1] - a, peaks]

    sc, reasons = assess(x, peaks, fs, False)
    j = np.flatnonzero(a + peaks == r1)
    assert len(j) == 1
    i = int(j[0]) - 1
    assert a + peaks[i] == r0
    score = float(min(sc[i], sc[i + 1]))
    dec = decision(i, sc, reasons, THRESHOLD)
    flat_len, _ = longest_identical_run(x[r0 - a : r1 - a + 1, 0])

    other = "neurokit" if case["method"] == "xqrs" else "xqrs"
    other_samples = (
        np.array([int(row["sample"]) for row in stream if row["method"] == other])
        - offset
    )
    second_count = int(((other_samples > r0) & (other_samples < r1)).sum())
    return {
        "x": x,
        "peaks": peaks,
        "fs": fs,
        "i": i,
        "score": score,
        "decision": dec,
        "saved_score": float(row["score"]),
        "saved_decision": row["decision"],
        "flat_s": flat_len / fs,
        "second_count": second_count,
        "other_peaks": other_samples,
        "r0": r0,
        "r1": r1,
        "a": a,
    }


@pytest.mark.parametrize("case", LONG_CASES, ids=[c["segment"] for c in LONG_CASES])
def test_legacy_accepts_long_case(case):
    data = long_case_inputs(case)
    assert data["decision"] == "accept"
    assert data["score"] >= THRESHOLD
    assert data["saved_decision"] == "accept"
    assert data["score"] == pytest.approx(data["saved_score"], abs=1e-3)
    assert data["flat_s"] >= case["min_flat_s"]
    assert data["second_count"] >= case["min_second_proposals"]


def make_ecg(fs: int, seconds: int, peaks: np.ndarray) -> np.ndarray:
    t = np.arange(fs * seconds)
    y = 0.02 * np.sin(t / fs * 2)
    for p in peaks:
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2)
    return y[:, None]


def build_synthetic_cases(fs: int) -> dict[str, dict]:
    x, truth = artificial(fs, 30)
    cases: dict[str, dict] = {}

    cases["deleted_peak"] = {
        "x": x,
        "truth": truth,
        "proposals": np.delete(truth, 10),
    }

    false = int(truth[10] + 0.4 * fs)
    cases["inserted_false_peak"] = {
        "x": x,
        "truth": truth,
        "proposals": np.insert(truth, 11, false),
    }

    cases["two_misses"] = {
        "x": x,
        "truth": truth,
        "proposals": np.delete(truth, [10, 15]),
    }

    rng = np.random.default_rng(0)
    rr = rng.uniform(0.55, 1.15, size=30)
    peaks = [fs // 2]
    for value in rr:
        nxt = peaks[-1] + int(round(value * fs))
        if nxt < fs * 30 - fs // 4:
            peaks.append(nxt)
    peaks = np.array(peaks)
    cases["irregular_rhythm"] = {
        "x": make_ecg(fs, 30, peaks),
        "truth": peaks,
        "proposals": peaks,
    }

    peaks2 = list(truth[:11])
    nxt = int(truth[10] + 1.6 * fs)
    while nxt < fs * 30 - fs // 4:
        peaks2.append(nxt)
        nxt += int(0.8 * fs)
    peaks2 = np.array(peaks2)
    cases["single_long_interval"] = {
        "x": make_ecg(fs, 30, peaks2),
        "truth": peaks2,
        "proposals": peaks2,
    }

    xa = x.copy()
    xa[int(truth[15]) :] *= 0.5
    cases["amplitude_change"] = {
        "x": xa,
        "truth": truth,
        "proposals": truth,
    }

    cases["inversion"] = {
        "x": -x,
        "truth": truth,
        "proposals": truth,
    }

    off = int(truth[0] - int(0.05 * fs))
    end = int(truth[-1] + int(0.05 * fs) + 1)
    pe = truth - off
    cases["block_edge"] = {
        "x": x[off:end],
        "truth": pe,
        "proposals": pe,
    }
    return cases


_CACHE: dict[int, dict[str, dict]] = {}


def synthetic_cases(fs: int) -> dict[str, dict]:
    if fs not in _CACHE:
        _CACHE[fs] = build_synthetic_cases(fs)
    return _CACHE[fs]


def legacy_decisions(case: dict, fs: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    sc, reasons = assess(case["x"], case["proposals"], fs, False)
    decisions = [
        decision(i, sc, reasons, THRESHOLD) for i in range(len(case["proposals"]) - 1)
    ]
    return sc, reasons, decisions


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_deleted_peak(fs):
    case = synthetic_cases(fs)["deleted_peak"]
    assert len(case["proposals"]) == len(case["truth"]) - 1
    sc, reasons, _ = legacy_decisions(case, fs)
    assert decision(9, sc, reasons, THRESHOLD) == "accept"
    assert min(sc[9], sc[10]) >= THRESHOLD
    assert case["proposals"][10] - case["proposals"][9] == round(1.6 * fs)
    assert decision(8, sc, reasons, THRESHOLD) == "accept"
    assert decision(10, sc, reasons, THRESHOLD) == "accept"


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_rejects_inserted_false_peak(fs):
    case = synthetic_cases(fs)["inserted_false_peak"]
    sc, reasons, _ = legacy_decisions(case, fs)
    assert decision(10, sc, reasons, THRESHOLD) == "right_template"
    assert decision(11, sc, reasons, THRESHOLD) == "left_template"
    assert min(sc[10], sc[11]) < THRESHOLD
    assert min(sc[11], sc[12]) < THRESHOLD


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_two_misses(fs):
    case = synthetic_cases(fs)["two_misses"]
    sc, reasons, _ = legacy_decisions(case, fs)
    for i in (9, 13):
        assert decision(i, sc, reasons, THRESHOLD) == "accept"
        assert min(sc[i], sc[i + 1]) >= THRESHOLD
        assert case["proposals"][i + 1] - case["proposals"][i] == round(1.6 * fs)


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_irregular_rhythm_control(fs):
    case = synthetic_cases(fs)["irregular_rhythm"]
    sc, _, decisions = legacy_decisions(case, fs)
    assert all(d == "accept" for d in decisions)
    assert sc.min() >= THRESHOLD


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_single_long_interval_control(fs):
    case = synthetic_cases(fs)["single_long_interval"]
    sc, reasons, decisions = legacy_decisions(case, fs)
    assert decision(10, sc, reasons, THRESHOLD) == "accept"
    assert case["proposals"][11] - case["proposals"][10] == round(1.6 * fs)
    assert all(d == "accept" for d in decisions)


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_amplitude_change_control(fs):
    case = synthetic_cases(fs)["amplitude_change"]
    sc, _, decisions = legacy_decisions(case, fs)
    assert all(d == "accept" for d in decisions)
    assert sc.min() >= THRESHOLD


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_accepts_inversion_control(fs):
    case = synthetic_cases(fs)["inversion"]
    _, _, decisions = legacy_decisions(case, fs)
    assert all(d == "accept" for d in decisions)


@pytest.mark.parametrize("fs", [100, 125])
def test_legacy_rejects_block_edge(fs):
    case = synthetic_cases(fs)["block_edge"]
    sc, reasons, _ = legacy_decisions(case, fs)
    last = len(case["proposals"]) - 2
    assert decision(0, sc, reasons, THRESHOLD) == "left_incomplete"
    assert decision(last, sc, reasons, THRESHOLD) == "right_incomplete"
    assert decision(1, sc, reasons, THRESHOLD) == "accept"
    assert sc[0] == 0 and sc[-1] == 0


@pytest.mark.parametrize("case", LONG_CASES, ids=[c["segment"] for c in LONG_CASES])
def test_v2_does_not_accept_long_case(case):
    data = long_case_inputs(case)
    other = data["other_peaks"] - data["a"]
    results = assess_intervals(
        data["x"],
        data["peaks"],
        data["fs"],
        V2_CONFIG,
        other_peaks=other,
        ppg_ok=False,
    )
    target = [
        r
        for r in results
        if r.start == data["r0"] - data["a"] and r.end == data["r1"] - data["a"]
    ]
    assert len(target) == 1
    result = target[0]
    assert result.decision.label in ("reject", "review")
    assert result.decision.label != "accept"
    assert result.decision.reasons
    assert result.decision.score < V2_CONFIG["rejection_v2"]["accept_threshold"]


@pytest.mark.parametrize("fs", [100, 125])
def test_v2_deleted_peak(fs):
    case = synthetic_cases(fs)["deleted_peak"]
    results = assess_intervals(case["x"], case["proposals"], fs, V2_CONFIG)
    assert results[9].decision.label == "reject"
    assert "internal_candidate" in results[9].decision.reasons
    assert results[9].decision.score == 0.0
    assert results[8].decision.label == "accept"
    assert results[10].decision.label == "accept"
    assert results[8].decision.reasons == ()
    assert results[10].decision.reasons == ()


LONG_CASE_EXPECTED = {
    "3346682_0003": {
        "reasons": {
            "flat",
            "near_constant",
            "low_variability",
            "saturation",
            "detector_disagreement",
            "internal_candidate",
        },
        "neighbors": ["accept", "accept"],
    },
    "3034224_0060": {
        "reasons": {"detector_disagreement", "internal_candidate"},
        "neighbors": ["review"],
    },
    "x30": {
        "reasons": {
            "flat",
            "near_constant",
            "low_variability",
            "saturation",
            "detector_disagreement",
            "neighbor_deficit",
        },
        "neighbors": ["reject", "reject"],
    },
}


@pytest.mark.parametrize("case", LONG_CASES, ids=[c["segment"] for c in LONG_CASES])
def test_v2_long_case_reasons_and_neighbors(case):
    data = long_case_inputs(case)
    other = data["other_peaks"] - data["a"]
    results = assess_intervals(
        data["x"],
        data["peaks"],
        data["fs"],
        V2_CONFIG,
        other_peaks=other,
        ppg_ok=False,
    )
    target = [
        r
        for r in results
        if r.start == data["r0"] - data["a"] and r.end == data["r1"] - data["a"]
    ]
    assert len(target) == 1
    result = target[0]
    expected = LONG_CASE_EXPECTED[case["segment"]]
    assert result.decision.label == "reject"
    assert expected["reasons"] <= set(result.decision.reasons)
    idx = results.index(result)
    neighbors = []
    for k in (idx - 1, idx + 1):
        if 0 <= k < len(results):
            neighbors.append(results[k].decision.label)
    assert neighbors == expected["neighbors"]


@pytest.mark.parametrize("fs", [100, 125])
def test_v2_inserted_false_peak(fs):
    case = synthetic_cases(fs)["inserted_false_peak"]
    results = assess_intervals(case["x"], case["proposals"], fs, V2_CONFIG)
    assert results[10].decision.label != "accept"
    assert results[11].decision.label != "accept"
    assert results[9].decision.label == "accept"
    assert results[12].decision.label == "accept"


@pytest.mark.parametrize("fs", [100, 125])
def test_v2_two_misses(fs):
    case = synthetic_cases(fs)["two_misses"]
    results = assess_intervals(case["x"], case["proposals"], fs, V2_CONFIG)
    assert results[9].decision.label != "accept"
    assert results[13].decision.label != "accept"
    assert results[8].decision.label == "accept"
    assert results[14].decision.label == "accept"


@pytest.mark.parametrize("fs", [100, 125])
def test_v2_controls_not_penalized(fs):
    cases = synthetic_cases(fs)
    for name in ("irregular_rhythm", "amplitude_change", "inversion"):
        case = cases[name]
        results = assess_intervals(case["x"], case["proposals"], fs, V2_CONFIG)
        assert all(r.decision.label == "accept" for r in results), name
    long_case = cases["single_long_interval"]
    results = assess_intervals(long_case["x"], long_case["proposals"], fs, V2_CONFIG)
    assert results[10].decision.label != "reject"
    assert all(r.decision.label != "reject" for r in results)
    edge = cases["block_edge"]
    results = assess_intervals(edge["x"], edge["proposals"], fs, V2_CONFIG)
    assert results[0].decision.label != "accept"
    assert results[-1].decision.label != "accept"
    assert all(r.decision.label == "accept" for r in results[1:-1])
