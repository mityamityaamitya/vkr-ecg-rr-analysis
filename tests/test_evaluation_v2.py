"""Тесты метрик оценки v2, сопоставления, review и трёх способов проверки."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vkr.detection import artificial, detect, intervals
from vkr.evaluation import evaluate, format_metric, match, metric
from vkr.evaluation_v2 import (
    aggregate_counts,
    evaluate_rr,
    flatten_metrics,
    metrics_from_counts,
    peak_metrics,
    stage_masks,
)
from vkr.noise import variants_v2

ROOT = Path(__file__).resolve().parents[1]
C2 = json.loads((ROOT / "configs/v2.json").read_text())


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metric_numerator_denominator_and_no_estimate():
    item = metric(3, 4)
    assert item == {
        "numerator": 3,
        "denominator": 4,
        "value": 0.75,
        "status": "ok",
    }
    empty = metric(0, 0)
    assert empty["value"] is None
    assert empty["status"] == "нет оценки"
    assert format_metric(empty) == "нет оценки"
    assert format_metric(item) == "0.7500"

    counts = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "proposed": 0,
        "issued": 0,
        "matched": 0,
        "reference": 0,
        "absolute_ms": 0.0,
        "bad": 0,
        "unmatched_accepted": 0,
        "review": 0,
        "complete": True,
    }
    metrics = metrics_from_counts(counts)
    for name in (
        "se",
        "ppv",
        "f1",
        "coverage",
        "mae",
        "over50",
        "wrong",
        "review_share",
    ):
        assert metrics[name]["value"] is None
        assert metrics[name]["status"] == "нет оценки"
    flat = flatten_metrics(metrics)
    assert flat["coverage"] == "нет оценки"
    assert flat["coverage_num"] == 0
    assert flat["coverage_den"] == 0


def test_match_one_to_one_and_conflict_resolution():
    ref = np.array([0, 100, 200])
    pred = np.array([95, 105])
    # Оба предсказания равноудалены от ref=100; при равенстве выбирается
    # более ранняя пара (i=0, j=1), второе предсказание остаётся без пары.
    assert match(ref, pred, 10).tolist() == [1, -1]
    # Допуск ±100 мс при fs=100: 10 отсчётов входит, 11 — нет.
    assert match(np.array([100]), np.array([110]), 10).tolist() == [0]
    assert match(np.array([100]), np.array([111]), 10).tolist() == [-1]
    # Один эталонный пик не может быть сопоставлен двум предсказаниям.
    assert match(np.array([100]), np.array([100, 100]), 10).tolist() == [0, -1]


def test_rr_adjacency_and_no_rematching():
    ref = np.array([0, 100, 200, 300])
    pred = np.array([0, 100, 200, 300])
    ix, rr = intervals(pred, np.ones(301), 100)
    stages = {
        "before": {"keep": np.ones(3, dtype=bool), "review": np.zeros(3, dtype=bool)},
        "legacy": {
            "keep": np.array([True, False, True]),
            "review": np.zeros(3, dtype=bool),
        },
        "v2": {
            "keep": np.array([True, False, True]),
            "review": np.zeros(3, dtype=bool),
        },
    }
    result = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=True)
    assert result["stages"]["before"]["counts"]["matched"] == 3
    assert result["stages"]["legacy"]["counts"]["matched"] == 2
    assert result["stages"]["legacy"]["counts"]["issued"] == 2
    assert result["stages"]["legacy"]["counts"]["proposed"] == 3
    assert result["stages"]["legacy"]["metrics"]["coverage"]["value"] == pytest.approx(
        2 / 3
    )
    # Соседство в эталоне: пропуск эталонного пика между предсказаниями.
    pred2 = np.array([0, 100, 300])
    ix2, rr2 = intervals(pred2, np.ones(301), 100)
    stages2 = {
        "before": {
            "keep": np.ones(len(ix2), dtype=bool),
            "review": np.zeros(len(ix2), dtype=bool),
        }
    }
    result2 = evaluate_rr(ref, pred2, 100, ix2, rr2, stages2, complete=True)
    assert result2["stages"]["before"]["counts"]["matched"] == 1
    assert result2["stages"]["before"]["counts"]["unmatched_accepted"] == 1


def test_unmatched_accepted_and_wrong_complete():
    ref = np.array([0, 100, 200, 300])
    pred = np.array([0, 100, 200, 300, 400])
    ix, rr = intervals(pred, np.ones(401), 100)
    stages = {
        "before": {
            "keep": np.ones(len(ix), dtype=bool),
            "review": np.zeros(len(ix), dtype=bool),
        }
    }
    result = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=True)
    counts = result["stages"]["before"]["counts"]
    metrics = result["stages"]["before"]["metrics"]
    assert counts["issued"] == 4
    assert counts["matched"] == 3
    assert counts["unmatched_accepted"] == 1
    assert metrics["wrong"]["numerator"] == 1
    assert metrics["wrong"]["denominator"] == 4
    assert metrics["wrong"]["value"] == pytest.approx(0.25)
    # Без полного эталона wrong не оценивается.
    result_incomplete = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=False)
    assert (
        result_incomplete["stages"]["before"]["metrics"]["wrong"]["status"]
        == "нет оценки"
    )
    # Полный отказ не прячется за нулевой ошибкой.
    empty_stage = {
        "before": {
            "keep": np.zeros(len(ix), dtype=bool),
            "review": np.zeros(len(ix), dtype=bool),
        }
    }
    failed = evaluate_rr(ref, pred, 100, ix, rr, empty_stage, complete=True)
    failed_metrics = failed["stages"]["before"]["metrics"]
    assert failed["stages"]["before"]["counts"]["issued"] == 0
    assert failed_metrics["coverage"]["value"] == 0.0
    assert failed_metrics["wrong"]["status"] == "нет оценки"


def test_review_not_issued_and_review_share():
    ref = np.array([0, 100, 200, 300])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(301), 100)
    score = np.array([0.9, 0.5, 0.9])
    labels = np.array(["accept", "review", "accept"], dtype=object)
    stages = stage_masks(labels, score, 0.65)
    result = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=True)
    v2 = result["stages"]["v2"]
    assert v2["counts"]["issued"] == 2
    assert v2["counts"]["review"] == 1
    assert v2["metrics"]["review_share"]["numerator"] == 1
    assert v2["metrics"]["review_share"]["denominator"] == 3
    assert v2["metrics"]["review_share"]["value"] == pytest.approx(1 / 3)
    assert v2["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)
    # Старый evaluate на тех же данных: review не входит в accepted.
    rows = evaluate(ref, pred, 100, ix, rr, score, C2, True, labels=labels)
    main = [r for r in rows if r["cut"] == C2["rejection_v2"]["accept_threshold"]][0]
    assert main["accepted"] == 2
    assert main["review"] == 1
    assert main["review_share"] == pytest.approx(1 / 3)
    assert main["unmatched_accepted"] == 0
    assert main["coverage_num"] == 2 and main["coverage_den"] == 3


def test_peak_metrics_and_aggregate_counts():
    ref = np.array([0, 100, 200, 300])
    pred = np.array([0, 100, 200, 400])
    peaks = peak_metrics(ref, pred, 100)
    assert peaks["counts"] == {"tp": 3, "fp": 1, "fn": 1}
    assert peaks["metrics"]["se"]["value"] == pytest.approx(3 / 4)
    assert peaks["metrics"]["ppv"]["value"] == pytest.approx(3 / 4)
    assert peaks["metrics"]["f1"]["value"] == pytest.approx(3 / 4)
    total = aggregate_counts(
        [
            {
                "tp": 1,
                "fp": 0,
                "fn": 1,
                "proposed": 2,
                "issued": 1,
                "matched": 1,
                "reference": 2,
                "absolute_ms": 10.0,
                "bad": 0,
                "unmatched_accepted": 0,
                "review": 1,
                "complete": True,
            },
            {
                "tp": 2,
                "fp": 1,
                "fn": 0,
                "proposed": 3,
                "issued": 2,
                "matched": 2,
                "reference": 2,
                "absolute_ms": 20.0,
                "bad": 1,
                "unmatched_accepted": 0,
                "review": 0,
                "complete": True,
            },
        ],
        complete=True,
    )
    assert total["tp"] == 3 and total["proposed"] == 5 and total["review"] == 1
    metrics = metrics_from_counts(total)
    assert metrics["coverage"]["numerator"] == 3
    assert metrics["coverage"]["denominator"] == 4
    assert metrics["mae"]["numerator"] == 30.0
    assert metrics["mae"]["denominator"] == 3


def test_leave_one_out_c05_c06():
    apnea = _load_script("evaluate_apnea.py")

    def record(name: str, issued: int, matched: int, bad: int) -> dict:
        counts = {
            "tp": matched,
            "fp": 0,
            "fn": 0,
            "proposed": issued,
            "issued": issued,
            "matched": matched,
            "reference": matched,
            "absolute_ms": float(bad * 100),
            "bad": bad,
            "unmatched_accepted": issued - matched,
            "review": 0,
            "complete": True,
        }
        metrics = metrics_from_counts(counts)
        stages = {
            stage: {"counts": counts, "metrics": metrics}
            for stage in ("before", "legacy", "v2")
        }
        return {
            "record": name,
            "methods": {
                method: {"result": {"stages": stages}}
                for method in ("xqrs", "neurokit")
            },
        }

    records = [
        record("c05", 10, 9, 1),
        record("c06", 20, 18, 2),
        record("a01", 30, 30, 0),
    ]
    rows = apnea._leave_one_out(records, C2)
    by_scope = {(r["scope"], r["method"], r["stage"]): r for r in rows}
    full = by_scope[("full", "xqrs", "v2")]
    no_c05 = by_scope[("exclude_c05", "xqrs", "v2")]
    no_c06 = by_scope[("exclude_c06", "xqrs", "v2")]
    no_both = by_scope[("exclude_c05_c06", "xqrs", "v2")]
    assert full["count_issued"] == 60
    assert no_c05["count_issued"] == 50
    assert no_c06["count_issued"] == 40
    assert no_both["count_issued"] == 30
    assert no_c05["delta_count_issued"] == -10
    assert no_c06["delta_count_issued"] == -20
    assert no_c05["n_records"] == 2
    assert no_both["n_records"] == 1


def test_synthetic_known_peaks_and_controls():
    synthetic = _load_script("evaluate_synthetic.py")
    fs = 100
    x, truth, _ = synthetic.make_synthetic(fs)
    assert len(truth) > 20
    assert np.all(np.diff(truth) > 0)
    cases = synthetic.peak_cases(fs)
    deleted = synthetic.evaluate_case(
        cases["deleted_peak"]["x"],
        cases["deleted_peak"]["truth"],
        cases["deleted_peak"]["proposals"],
        fs,
        C2,
        complete=True,
    )
    before = deleted["stages"]["before"]
    v2 = deleted["stages"]["v2"]
    assert before["counts"]["unmatched_accepted"] == 1
    assert before["metrics"]["wrong"]["value"] > 0
    assert v2["counts"]["unmatched_accepted"] == 0
    assert v2["counts"]["issued"] < before["counts"]["issued"]
    assert v2["metrics"]["wrong"]["value"] == 0
    # Контроли: неравномерный ритм, изменение амплитуды, инверсия не теряют RR.
    for name in ("irregular_rhythm", "amplitude_change", "inversion"):
        case = cases[name]
        result = synthetic.evaluate_case(
            case["x"], case["truth"], case["proposals"], fs, C2, complete=True
        )
        assert (
            result["stages"]["v2"]["counts"]["issued"]
            == result["stages"]["before"]["counts"]["issued"]
        )
        assert result["stages"]["v2"]["metrics"]["wrong"]["value"] == 0


def test_ppg_only_peak_identity():
    x = np.repeat(artificial(100, 30)[0], 2, axis=1)
    clean = {m: detect(x[:, 0], 100, m) for m in ("xqrs", "neurokit")}
    items = list(variants_v2(x, 100, "identity", C2))
    ppg_checked = 0
    ecg_cache: dict[
        tuple[str, float, str], tuple[np.ndarray, dict[str, np.ndarray]]
    ] = {}
    both_checked = 0
    for y, tag, _ in items:
        target = tag["target"]
        if target == "ppg":
            assert np.array_equal(y[:, 0], x[:, 0], equal_nan=True)
            for method in ("xqrs", "neurokit"):
                assert np.array_equal(detect(y[:, 0], 100, method), clean[method])
            ppg_checked += 1
        elif target == "ecg":
            ecg_cache[(tag["kind"], float(tag["level"]), tag["variant"])] = (
                y[:, 0].copy(),
                {m: detect(y[:, 0], 100, m) for m in ("xqrs", "neurokit")},
            )
        elif target == "both":
            ref_ecg, ref_peaks = ecg_cache[
                (tag["kind"], float(tag["level"]), tag["variant"])
            ]
            assert np.array_equal(y[:, 0], ref_ecg, equal_nan=True)
            for method in ("xqrs", "neurokit"):
                assert np.array_equal(detect(y[:, 0], 100, method), ref_peaks[method])
            both_checked += 1
    assert ppg_checked > 0 and both_checked > 0
