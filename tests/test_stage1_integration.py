"""Интеграционные тесты этапа 1: единые пороги, режимы, манифесты, валидатор."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vkr import data, experiment
from vkr.config import load_config, validate_config
from vkr.decision import decide_for_mode
from vkr.detection import artificial, intervals
from vkr.evaluation import NO_ESTIMATE, evaluate
from vkr.evaluation_v2 import evaluate_rr, stage_masks_from_features
from vkr.interval_rejection import rejection_params
from vkr.rejection import assess_intervals_for_mode

ROOT = Path(__file__).resolve().parents[1]
C2 = json.loads((ROOT / "configs/v2.json").read_text())
ACCEPT = C2["rejection_v2"]["accept_threshold"]
REJECT = C2["rejection_v2"]["reject_threshold"]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_ppg(fs: int, n: int, peaks: np.ndarray, delay_s: float = 0.25) -> np.ndarray:
    t = np.arange(n)
    y = np.zeros(n)
    for p in peaks:
        y += np.exp(-0.5 * ((t - (p + delay_s * fs)) / (0.05 * fs)) ** 2)
    return y


def _evaluate_from_results(x, truth, proposals, fs, mode="v2_ecg", breaks=0):
    results = assess_intervals_for_mode(
        x, proposals, fs, mode, C2, breaks=None, ppg_ok=False
    )
    by_end = {int(r.end): r for r in results}
    ix, rr = intervals(proposals, x[:, 0], fs)
    score = []
    reasons = []
    for i in ix:
        r = by_end[int(proposals[i + 1])]
        score.append(r.decision.score)
        reasons.append(r.decision.reasons)
    return evaluate(
        truth,
        proposals,
        fs,
        ix,
        rr,
        score,
        C2,
        True,
        reasons=reasons,
        mode=mode,
        threshold=ACCEPT,
        breaks=breaks,
        version="v2",
        rejection_mode=mode,
        ppg_mode="off",
        detector="proposals",
    )


def test_evaluate_cut_label_partition_and_recompute():
    fs = 100
    x, truth = artificial(fs, 30)
    proposals = np.delete(truth, 10)
    rows = _evaluate_from_results(x, truth, proposals, fs)
    cuts = [r["cut"] for r in rows]
    assert ACCEPT in cuts and 0.65 not in cuts
    main = [r for r in rows if r["cut"] == ACCEPT][0]
    assert main["threshold"] == ACCEPT
    assert main["version"] == "v2"
    assert main["rejection_mode"] == "v2_ecg"
    assert main["ppg_mode"] == "off"
    assert main["detector"] == "proposals"
    for row in rows:
        assert row["accepted"] + row["review"] + row["reject"] == row["proposed"]
        assert row["breaks"] == 0
        assert row["proposed"] == len(proposals) - 1
    before = [r for r in rows if r["cut"] == 0.0][0]
    assert before["accepted"] == before["proposed"]
    assert before["review"] == 0 and before["reject"] == 0
    # На 0.85 решения пересчитаны из признаков, а не фильтрацией accept.
    results = assess_intervals_for_mode(
        x, proposals, fs, "v2_ecg", C2, breaks=None, ppg_ok=False
    )
    by_end = {int(r.end): r for r in results}
    ix, _ = intervals(proposals, x[:, 0], fs)
    expected = {"accept": 0, "review": 0, "reject": 0}
    for i in ix:
        r = by_end[int(proposals[i + 1])]
        label = decide_for_mode(
            r.decision.reasons,
            r.decision.score,
            rejection_params(C2),
            mode="v2_ecg",
            threshold=0.85,
        ).label
        expected[label] += 1
    row85 = [r for r in rows if r["cut"] == 0.85][0]
    assert row85["accepted"] == expected["accept"]
    assert row85["review"] == expected["review"]
    assert row85["reject"] == expected["reject"]


def test_evaluate_no_rejection_breaks_and_no_estimate():
    ref = np.array([0, 100, 200, 300])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(301), 100)
    rows = evaluate(
        ref,
        pred,
        100,
        ix,
        rr,
        [None, None, None],
        C2,
        True,
        reasons=[(), (), ()],
        mode="no_rejection",
        breaks=2,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["cut"] == 0.0
    assert row["accepted"] == row["proposed"] == 3
    assert row["review"] == 0 and row["reject"] == 0
    assert row["breaks"] == 2
    assert row["version"] == "no_rejection"
    assert row["rejection_mode"] == "no_rejection"
    assert row["ppg_mode"] == "off"
    # Пустой знаменатель — «нет оценки», не nan/0.
    far = np.array([1000, 1100, 1200, 1300])
    rows_far = evaluate(
        ref,
        far,
        100,
        ix,
        rr,
        [0.9, 0.9, 0.9],
        C2,
        True,
        reasons=[(), (), ()],
        mode="v2_ecg",
        threshold=ACCEPT,
    )
    main = [r for r in rows_far if r["cut"] == ACCEPT][0]
    assert main["matched"] == 0
    assert main["mae"] == NO_ESTIMATE
    assert main["over50"] == NO_ESTIMATE
    assert main["wrong"] == 1.0


def test_evaluate_equality_boundaries():
    ref = np.array([0, 100, 200, 300, 400])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(401), 100)
    score = [0.75, 0.35, 0.3499, 0.7501]
    rows = evaluate(
        ref,
        pred,
        100,
        ix,
        rr,
        score,
        C2,
        True,
        reasons=[(), (), (), ()],
        mode="v2_ecg",
        threshold=ACCEPT,
    )
    main = [r for r in rows if r["cut"] == ACCEPT][0]
    assert main["accepted"] == 2  # 0.75 и 0.7501
    assert main["review"] == 1  # 0.35 == reject_threshold -> review
    assert main["reject"] == 1  # 0.3499 < reject_threshold


def test_stage_masks_from_features_recomputes_all_thresholds():
    reasons = [(), ("near_double_rr",), ("flat",), ()]
    score = [0.6, 0.9, 0.9, 0.3]
    params = rejection_params(C2)
    masks = stage_masks_from_features(
        reasons, score, params, [0.5, 0.75, 0.85], mode="v2_ecg"
    )
    assert masks[0.5]["keep"].tolist() == [True, False, False, False]
    assert masks[0.5]["review"].tolist() == [False, True, False, False]
    assert masks[0.5]["reject"].tolist() == [False, False, True, True]
    assert masks[0.75]["keep"].tolist() == [False, False, False, False]
    assert masks[0.75]["review"].tolist() == [True, True, False, False]
    assert masks[0.75]["reject"].tolist() == [False, False, True, True]
    for t in (0.5, 0.75, 0.85):
        for k in range(len(reasons)):
            direct = decide_for_mode(
                reasons[k], score[k], params, mode="v2_ecg", threshold=t
            ).label
            assert masks[t]["keep"][k] == (direct == "accept")
            assert masks[t]["review"][k] == (direct == "review")
            assert masks[t]["reject"][k] == (direct == "reject")
    # evaluate_rr учитывает reject и breaks отдельно.
    ref = np.array([0, 100, 200, 300, 400])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(401), 100)
    stages = {"v2": masks[0.75]}
    result = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=True, breaks=2)
    counts = result["stages"]["v2"]["counts"]
    assert counts["proposed"] == 4
    assert counts["issued"] + counts["review"] + counts["reject"] == 4
    assert counts["breaks"] == 2
    metrics = result["stages"]["v2"]["metrics"]
    assert metrics["reject_share"]["numerator"] == 2
    assert metrics["breaks_share"]["numerator"] == 2
    assert metrics["breaks_share"]["denominator"] == 6


def test_report_aggregate_and_report_no_estimate(tmp_path, monkeypatch):
    from vkr import report

    rows = [
        {
            "reference_type": "known",
            "method": "xqrs",
            "cut": "0.75",
            "version": "v2",
            "threshold": "0.75",
            "rejection_mode": "v2_ecg",
            "ppg_mode": "off",
            "detector": "xqrs",
            "tp": 1,
            "fp": 0,
            "fn": 1,
            "accepted": 1,
            "issued": 1,
            "matched": 0,
            "proposed": 2,
            "reference": 2,
            "absolute_ms": 0.0,
            "bad": 0,
            "review": 1,
            "reject": 0,
            "breaks": 1,
        }
    ]
    keys = [
        "reference_type",
        "method",
        "cut",
        "version",
        "threshold",
        "rejection_mode",
        "ppg_mode",
        "detector",
    ]
    agg = list(report.aggregate(rows, keys))
    assert len(agg) == 1
    item = agg[0]
    assert item["reject"] == 0 and item["breaks"] == 1
    assert item["mae"] == NO_ESTIMATE
    assert item["over50"] == NO_ESTIMATE
    assert item["review_share"] == pytest.approx(0.5)
    assert item["reject_share"] == 0.0
    # report.report читает metrics CSV и пишет агрегаты без падения на «нет оценки».
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        data.set_paths(tmp_path)
        data.T.mkdir(parents=True)
        data.F.mkdir(parents=True)
        fields = [
            "patient",
            "record",
            "id",
            "sample",
            "fs",
            "source",
            "kind",
            "level",
            "target",
            "method",
            "reference_type",
            "cut",
            "version",
            "threshold",
            "rejection_mode",
            "ppg_mode",
            "detector",
            "tp",
            "fp",
            "fn",
            "accepted",
            "issued",
            "matched",
            "proposed",
            "reference",
            "absolute_ms",
            "bad",
            "review",
            "reject",
            "breaks",
            "se",
            "ppv",
            "f1",
            "mae",
            "over50",
            "retained",
            "coverage",
            "wrong",
            "review_share",
            "reject_share",
        ]
        with (data.T / "pilot_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(
                {
                    "patient": "model",
                    "record": "model",
                    "id": "m_0",
                    "sample": 0,
                    "fs": 100,
                    "source": "artificial",
                    "kind": "control",
                    "level": 0.0,
                    "target": "none",
                    "method": "xqrs",
                    "reference_type": "known",
                    "cut": 0.75,
                    "version": "v2",
                    "threshold": 0.75,
                    "rejection_mode": "v2_ecg",
                    "ppg_mode": "off",
                    "detector": "xqrs",
                    "tp": 1,
                    "fp": 0,
                    "fn": 1,
                    "accepted": 1,
                    "issued": 1,
                    "matched": 0,
                    "proposed": 2,
                    "reference": 2,
                    "absolute_ms": 0.0,
                    "bad": 0,
                    "review": 1,
                    "reject": 0,
                    "breaks": 1,
                    "se": 0.5,
                    "ppv": 1.0,
                    "f1": 0.6667,
                    "mae": NO_ESTIMATE,
                    "over50": NO_ESTIMATE,
                    "retained": 0.5,
                    "coverage": 0.0,
                    "wrong": NO_ESTIMATE,
                    "review_share": 0.5,
                    "reject_share": 0.0,
                }
            )
        report.report("pilot")
        assert (data.T / "pilot_overall.csv").exists()
        assert (data.T / "pilot_groups.csv").exists()
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def _write_new_schema_dir(root: Path) -> None:
    data.set_paths(root)
    data.T.mkdir(parents=True)
    (data.T / "pilot.json").write_text(json.dumps(C2))
    (data.T / "batch.json").write_text(json.dumps(C2))
    base = dict(
        id="s_0",
        kind="control",
        target="none",
        level=0,
        method="xqrs",
        fs=100,
    )
    with (data.T / "pilot_peaks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(base) + ["sample", "relative_samples"])
        w.writeheader()
        w.writerow(dict(base, sample=0, relative_samples="0 80 160 240"))
    rr_fields = list(base) + [
        "end",
        "rr_ms",
        "score",
        "decision",
        "reasons",
        "features",
        "legacy_score",
        "version",
        "ppg_available",
        "ppg_requested",
        "ppg_influenced",
        "threshold",
        "rejection_mode",
        "ppg_mode",
        "detector",
        "breaks",
    ]
    with (data.T / "pilot_rr.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rr_fields)
        w.writeheader()
        common = dict(
            base,
            features="{}",
            legacy_score=0.9,
            version="v2",
            ppg_available=False,
            ppg_requested=False,
            ppg_influenced=False,
            threshold=ACCEPT,
            rejection_mode="v2_ecg",
            ppg_mode="off",
            detector="xqrs",
        )
        w.writerow(
            dict(
                common,
                end=80,
                rr_ms=800,
                score=0.9,
                decision="accept",
                reasons="",
                breaks=0,
            )
        )
        w.writerow(
            dict(
                common,
                end=160,
                rr_ms=800,
                score=0.5,
                decision="review",
                reasons="borderline_score",
                breaks=0,
            )
        )
        w.writerow(
            dict(
                common,
                end=240,
                rr_ms="",
                score="",
                decision="start_or_gap",
                reasons="",
                features="",
                legacy_score="",
                version="",
                ppg_available="",
                ppg_requested="",
                ppg_influenced="",
                breaks=1,
            )
        )
    metric_fields = list(base) + [
        "cut",
        "threshold",
        "version",
        "rejection_mode",
        "ppg_mode",
        "detector",
        "breaks",
        "reject",
        "review",
        "accepted",
        "proposed",
        "matched",
        "reference",
        "mae",
        "over50",
        "retained",
        "coverage",
        "wrong",
        "review_share",
        "reject_share",
    ]
    with (data.T / "pilot_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=metric_fields)
        w.writeheader()
        for cut, accepted, review, reject in (
            (0.0, 2, 0, 0),
            (ACCEPT, 1, 1, 0),
            (0.85, 1, 1, 0),
        ):
            w.writerow(
                dict(
                    base,
                    cut=cut,
                    threshold=cut,
                    version="v2",
                    rejection_mode="v2_ecg",
                    ppg_mode="off",
                    detector="xqrs",
                    breaks=1,
                    reject=reject,
                    review=review,
                    accepted=accepted,
                    proposed=2,
                    matched=accepted,
                    reference=3,
                    mae=0.0,
                    over50=0.0,
                    retained=accepted / 2,
                    coverage=accepted / 3,
                    wrong=0.0,
                    review_share=review / 2,
                    reject_share=reject / 2,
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
    stream_header = [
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
        "ppg_requested",
        "ppg_influenced",
        "threshold",
        "rejection_mode",
        "ppg_mode",
        "detector",
        "breaks",
    ]
    with gzip.open(data.T / "batch/s.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(stream_header)
        w.writerow(
            [
                "xqrs",
                0,
                "",
                "",
                "start_or_gap",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                ACCEPT,
                "v2_ecg",
                "off",
                "xqrs",
                1,
            ]
        )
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
                False,
                False,
                ACCEPT,
                "v2_ecg",
                "off",
                "xqrs",
                0,
            ]
        )
        w.writerow(
            [
                "xqrs",
                160,
                800,
                0.5,
                "review",
                "borderline_score",
                "{}",
                0.9,
                "v2",
                False,
                False,
                False,
                ACCEPT,
                "v2_ecg",
                "off",
                "xqrs",
                0,
            ]
        )
        w.writerow(
            [
                "xqrs",
                240,
                "",
                "",
                "start_or_gap",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                ACCEPT,
                "v2_ecg",
                "off",
                "xqrs",
                1,
            ]
        )


def test_validator_new_schema_and_corruption(tmp_path):
    vr = _load_script("validate_results.py")
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        _write_new_schema_dir(tmp_path / "ok")
        vr.validate("pilot")
        vr.validate_streams()
        # Режим читается из первой строки. Проверка должна дойти и до второй.
        first_stream = data.T / "batch/s.csv.gz"
        with gzip.open(first_stream, "rt") as stream:
            stream_rows = list(csv.DictReader(stream))
        stream_rows[1]["rr_ms"] = "799"
        with gzip.open(first_stream, "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(stream_rows[0]))
            writer.writeheader()
            writer.writerows(stream_rows)
        with pytest.raises(ValueError, match="Ошибочный RR"):
            vr.validate_streams()
        # Намеренно неверная подпись порога.
        bad = tmp_path / "bad_cut"
        _write_new_schema_dir(bad)
        rows = list(csv.DictReader((data.T / "pilot_metrics.csv").open()))
        for r in rows:
            if float(r["cut"]) == ACCEPT:
                r["cut"] = "0.65"
        with (data.T / "pilot_metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with pytest.raises(ValueError, match="Подпись порога"):
            vr.validate("pilot")
        # Неверные счётчики.
        for field, delta in (
            ("accepted", 1),
            ("review", 1),
            ("reject", 1),
            ("proposed", 1),
            ("breaks", 1),
        ):
            bad = tmp_path / f"bad_{field}"
            _write_new_schema_dir(bad)
            rows = list(csv.DictReader((data.T / "pilot_metrics.csv").open()))
            for r in rows:
                if float(r["cut"]) == ACCEPT:
                    r[field] = str(int(r[field]) + delta)
            with (data.T / "pilot_metrics.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with pytest.raises(ValueError):
                vr.validate("pilot")
        # Неверное решение в RR-строке.
        bad = tmp_path / "bad_decision"
        _write_new_schema_dir(bad)
        rows = list(csv.DictReader((data.T / "pilot_rr.csv").open()))
        rows[1]["decision"] = "accept"
        rows[1]["score"] = "0.5"
        with (data.T / "pilot_rr.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with pytest.raises(ValueError):
            vr.validate("pilot")
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_blocks_modes_fields_and_ppg_fallback(tmp_path, monkeypatch):
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth)
    x2 = np.column_stack([x[:, 0], ppg])
    monkeypatch.setattr(experiment, "METHODS", ["energy"])
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: x2[a:b])
    s = dict(
        patient="model",
        record="model",
        segment="model100",
        fs=fs,
        n=len(x2),
        offset=0,
        path="dummy",
    )
    results = {}
    for mode in ("no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto"):
        folder = tmp_path / mode
        folder.mkdir()
        rows, stats = experiment.blocks_with_stats((s, C2, folder, mode))
        assert rows
        with gzip.open(folder / "dummy.csv.gz", "rt") as f:
            records = list(csv.DictReader(f))
        assert records
        assert {
            "version",
            "threshold",
            "rejection_mode",
            "ppg_mode",
            "detector",
            "breaks",
            "ppg_requested",
            "ppg_available",
            "ppg_influenced",
        } <= set(records[0])
        valid = [r for r in records if r["decision"] != "start_or_gap"]
        assert valid
        assert stats["proposed"] == len(valid)
        assert stats["accept"] + stats["review"] + stats["reject"] == stats["proposed"]
        assert stats["breaks"] == sum(
            1 for r in records if r["decision"] == "start_or_gap"
        )
        results[mode] = valid
        if mode == "no_rejection":
            assert all(r["decision"] == "accept" for r in valid)
            assert stats["review"] == 0 and stats["reject"] == 0
            assert all(r["version"] == "no_rejection" for r in valid)
        if mode == "v2_ecg":
            assert all(r["ppg_requested"] == "False" for r in valid)
            assert all(r["ppg_available"] == "False" for r in valid)
            assert all(r["ppg_influenced"] == "False" for r in valid)
            assert all(r["threshold"] == str(ACCEPT) for r in valid)
        if mode == "v2_ppg":
            assert all(r["ppg_requested"] == "True" for r in valid)
            assert all(r["ppg_mode"] == "on" for r in valid)
        if mode == "v2_auto":
            assert all(r["ppg_mode"] == "auto" for r in valid)
    # v2_ecg не зависит от PPG: с хорошей PPG решения те же.
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: x[a:b])
    folder = tmp_path / "v2_ecg_noppg"
    folder.mkdir()
    _, _ = experiment.blocks_with_stats((s, C2, folder, "v2_ecg"))
    with gzip.open(folder / "dummy.csv.gz", "rt") as f:
        no_ppg = [r for r in csv.DictReader(f) if r["decision"] != "start_or_gap"]
    assert [(r["sample"], r["decision"], r["score"]) for r in no_ppg] == [
        (r["sample"], r["decision"], r["score"]) for r in results["v2_ecg"]
    ]
    # v2_ppg при плохой PPG возвращается к ЭКГ.
    flat = np.column_stack([x[:, 0], np.ones(len(x))])
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: flat[a:b])
    folder = tmp_path / "v2_ppg_bad"
    folder.mkdir()
    _, _ = experiment.blocks_with_stats((s, C2, folder, "v2_ppg"))
    with gzip.open(folder / "dummy.csv.gz", "rt") as f:
        bad = [r for r in csv.DictReader(f) if r["decision"] != "start_or_gap"]
    assert all(r["ppg_requested"] == "True" for r in bad)
    assert all(r["ppg_available"] == "False" for r in bad)
    assert all(r["ppg_influenced"] == "False" for r in bad)
    assert [(r["sample"], r["decision"], r["score"]) for r in bad] == [
        (r["sample"], r["decision"], r["score"]) for r in no_ppg
    ]


def test_compare_uses_same_block_and_peaks_as_blocks(tmp_path, monkeypatch):
    fs = 100
    x, _ = artificial(fs, 30)
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    data.set_paths(tmp_path / "results")
    monkeypatch.setattr(experiment, "METHODS", ["energy"])
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: x[a:b])
    s = dict(
        patient="model",
        record="model",
        segment="model100",
        fs=fs,
        n=len(x),
        offset=0,
        path="dummy",
    )
    folder = tmp_path / "stream"
    folder.mkdir()
    _, stats = experiment.blocks_with_stats((s, C2, folder, "v2_ecg"))
    with gzip.open(folder / "dummy.csv.gz", "rt") as f:
        stream = [r for r in csv.DictReader(f) if r["decision"] != "start_or_gap"]
    out = {name: [] for name in ["masks", "metrics", "peaks", "rr", "review", "nk"]}
    experiment.compare(s, C2, 0, "artificial", out, draw=False, rejection_mode="v2_ecg")
    control = [
        r
        for r in out["rr"]
        if r["kind"] == "control"
        and r["target"] == "none"
        and float(r["level"]) == 0.0
        and r["decision"] != "start_or_gap"
    ]
    assert control
    stream_by_end = {int(r["sample"]): r for r in stream}
    for row in control:
        ref = stream_by_end[int(row["end"])]
        assert row["decision"] == ref["decision"]
        assert float(row["score"]) == float(ref["score"])
        assert row["reasons"] == ref["reasons"]
        assert row["version"] == ref["version"]
        assert float(row["threshold"]) == float(ref["threshold"])
        assert row["rejection_mode"] == ref["rejection_mode"]
        assert row["ppg_mode"] == ref["ppg_mode"]
        assert row["detector"] == ref["detector"]
        assert int(row["breaks"]) == int(ref["breaks"])
    # Метрики основного порога согласованы со счётчиками потока.
    main = [
        r
        for r in out["metrics"]
        if r["kind"] == "control"
        and r["target"] == "none"
        and float(r["level"]) == 0.0
        and r["reference_type"] == "known"
        and float(r["cut"]) == ACCEPT
    ][0]
    assert main["proposed"] == len(control)
    assert main["accepted"] == sum(1 for r in control if r["decision"] == "accept")
    assert main["review"] == sum(1 for r in control if r["decision"] == "review")
    assert main["reject"] == sum(1 for r in control if r["decision"] == "reject")
    assert main["version"] == "v2"
    assert main["rejection_mode"] == "v2_ecg"
    assert main["ppg_mode"] == "off"
    assert main["detector"] == "energy"
    data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_compare_reads_context_block_like_blocks(tmp_path, monkeypatch):
    fs = 100
    x, _ = artificial(fs, 30)
    w = fs * C2["seconds"]
    context = int(C2["context_s"] * fs)
    # Сегмент с контекстом вокруг окна; окно в середине.
    n = w + 2 * context
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    data.set_paths(tmp_path / "results")
    monkeypatch.setattr(experiment, "METHODS", ["energy"])
    monkeypatch.setattr(experiment, "nk_quality", lambda x, fs: {})
    monkeypatch.setattr(experiment, "qrs", lambda p: np.array([], dtype=int))
    calls: list[tuple[int, int]] = []

    def fake_read(p, a, b, names):
        calls.append((a, b))
        return x[a:b]

    monkeypatch.setattr(experiment, "read", fake_read)
    s = dict(
        patient="model",
        record="model",
        segment="model100",
        fs=fs,
        n=n,
        offset=0,
        path="dummy",
    )
    start = context
    chunk_start = (start // (20 * w)) * (20 * w)
    a, b, _ = experiment._chunk_bounds(s, C2, chunk_start)
    out = {name: [] for name in ["masks", "metrics", "peaks", "rr", "review", "nk"]}
    experiment.compare(s, C2, start, "clean", out, draw=False, rejection_mode="v2_ecg")
    assert calls and calls[0] == (a, b)
    data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_cli_manifest_fields_for_modes(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import report

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    calls: list[tuple] = []

    def fake_run(c, pilot, workers, rejection_mode="v2_ecg"):
        calls.append((pilot, workers, rejection_mode))
        data.table("pilot_summary.csv", [{"windows": 1, "mode": rejection_mode}])
        return {
            "records": 1,
            "segments": 1,
            "windows": 1,
            "counters": {
                "proposed": 2,
                "accept": 1,
                "review": 1,
                "reject": 0,
                "breaks": 1,
            },
        }

    def fake_report(mode):
        calls.append(("report", mode))

    monkeypatch.setattr(experiment, "run", fake_run)
    monkeypatch.setattr(report, "report", fake_report)
    monkeypatch.setattr(
        cli,
        "collect_data_volume",
        lambda **kw: {
            "records": kw.get("records"),
            "segments": kw.get("segments"),
            "windows": kw.get("windows"),
        },
    )
    try:
        root = tmp_path / "run"
        cli.main(
            [
                "pilot",
                "--config",
                "configs/v2.json",
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
            ]
        )
        manifest = json.loads((root / "candidate/manifest.json").read_text())
        assert manifest["rejection_mode"] == "v2_ecg"
        assert manifest["threshold"] == ACCEPT
        assert manifest["ppg_mode"] == "off"
        assert manifest["version"] == "v2"
        assert manifest["detectors"] == ["xqrs", "neurokit"]
        assert manifest["counters"]["proposed"] == 2
        assert manifest["counters"]["breaks"] == 1
        before = (root / "candidate/manifest.json").read_bytes()
        for action in ("pilot", "batch"):
            with pytest.raises(SystemExit):
                cli.main(
                    [
                        action,
                        "--config",
                        "configs/v2.json",
                        "--results-dir",
                        str(root),
                        "--run-id",
                        "r1",
                        "--rejection-mode",
                        "v2_ppg",
                    ]
                )
            assert (root / "candidate/manifest.json").read_bytes() == before
        root = tmp_path / "ppg"
        cli.main(
            [
                "pilot",
                "--config",
                "configs/v2.json",
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
                "--rejection-mode",
                "v2_ppg",
            ]
        )
        manifest = json.loads((root / "candidate/manifest.json").read_text())
        assert manifest["rejection_mode"] == "v2_ppg"
        assert manifest["ppg_mode"] == "on"
        cli.main(
            [
                "pilot",
                "--config",
                "configs/v2.json",
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
                "--rejection-mode",
                "no_rejection",
            ]
        )
        manifest = json.loads((root / "baseline/manifest.json").read_text())
        assert manifest["rejection_mode"] == "no_rejection"
        assert manifest["threshold"] == 0.0
        assert manifest["version"] == "no_rejection"
        root = tmp_path / "legacy"
        cli.main(
            [
                "pilot",
                "--config",
                "configs/v2.json",
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
                "--rejection-mode",
                "legacy",
            ]
        )
        manifest = json.loads((root / "baseline/manifest.json").read_text())
        assert manifest["rejection_mode"] == "legacy"
        assert manifest["threshold"] == 0.65
        assert manifest["version"] == "legacy"
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_config_next_and_validation():
    c = load_config("configs/next.json")
    assert c["rejection_mode"] == "v2_ecg"
    assert c["ppg_mode"] == "off"
    assert c["rejection_v2"]["accept_threshold"] == 0.75
    assert c["rejection_v2"]["reject_threshold"] == 0.35
    assert c["threshold_grid"] == [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85]
    assert c["detectors"] == ["xqrs", "neurokit"]
    assert c["protocol"]["seed"] == 20261219
    assert c["protocol"]["min_coverage_variants"]
    assert c["protocol"]["tie_break"]
    assert c["protocol"]["split"]
    v2 = load_config("configs/v2.json")
    assert v2["rejection_v2"]["accept_threshold"] == 0.75
    with pytest.raises(ValueError, match="rejection_v2"):
        validate_config(
            dict(c, rejection_v2={"accept_threshold": 0.3, "reject_threshold": 0.5})
        )
    with pytest.raises(ValueError, match="rejection_v2"):
        validate_config(dict(c, rejection_v2={"accept_threshold": 0.75}))
    with pytest.raises(ValueError, match="rejection_mode"):
        validate_config(dict(c, rejection_mode="unknown"))
    with pytest.raises(ValueError, match="ppg_mode"):
        validate_config(dict(c, ppg_mode="maybe"))
    with pytest.raises(ValueError, match="threshold_grid"):
        validate_config(dict(c, threshold_grid=[0.75, 0.65]))
    with pytest.raises(ValueError, match="detectors"):
        validate_config(dict(c, detectors=[]))
    with pytest.raises(ValueError, match="protocol"):
        validate_config(dict(c, protocol={"seed": 1}))


def test_reproduce_cases_stage1_scenarios():
    repro = _load_script("reproduce_cases.py")
    for fs in (100, 125):
        cases = {c["name"]: c for c in repro.build_synthetic_cases(fs)}
        for name in (
            "three_pulses_extreme_peaks",
            "long_rr_with_normal_neighbors",
            "short_segment",
            "short_segment_long_rr",
            "flat_line",
            "gap_nan",
            "gap_breaks",
            "block_edge",
            "deleted_peak",
        ):
            assert name in cases
        three = cases["three_pulses_extreme_peaks"]
        assert three["truth"].tolist() == [round(0.4 * fs), fs, round(1.6 * fs)]
        assert np.array_equal(three["proposals"], three["truth"][[0, 2]])
        repro.evaluate_synthetic(three, fs)
        item = cases["three_pulses_extreme_peaks"]["suspicious"][0]
        assert item["v2_decision"] == "review"
        assert item["v2_score"] is None
        assert "insufficient_context" in item["v2_reasons"]
        assert item["decision"] == "left_too_few_beats"
        old_dec, old_score, _ = repro.old_v2_decision(
            item["v2_reasons"].split("|") if item["v2_reasons"] else [],
            item["v2_score"],
            item["v2_legacy_score"],
        )
        assert old_dec == "accept"
        assert old_score == 1.0
        repro.evaluate_synthetic(cases["long_rr_with_normal_neighbors"], fs)
        items = {
            s["pair"]: s for s in cases["long_rr_with_normal_neighbors"]["suspicious"]
        }
        assert items[8]["v2_decision"] == "review"
        assert "near_double_rr" in items[8]["v2_reasons"]
        assert items[7]["v2_decision"] == "accept"
        assert items[9]["v2_decision"] == "accept"
        repro.evaluate_synthetic(cases["flat_line"], fs)
        assert cases["flat_line"]["suspicious"][0]["v2_decision"] == "reject"
        assert "flat" in cases["flat_line"]["suspicious"][0]["v2_reasons"]
        repro.evaluate_synthetic(cases["gap_nan"], fs)
        assert cases["gap_nan"]["suspicious"][0]["v2_decision"] == "break"
        assert cases["gap_nan"]["suspicious"][0]["decision"] == "start_or_gap"
        repro.evaluate_synthetic(cases["gap_breaks"], fs)
        assert cases["gap_breaks"]["suspicious"][0]["v2_decision"] == "break"
        repro.evaluate_synthetic(cases["short_segment"], fs)
        assert cases["short_segment"]["suspicious"][0]["v2_decision"] == "review"
        assert (
            "insufficient_context"
            in cases["short_segment"]["suspicious"][0]["v2_reasons"]
        )
        short_item = cases["short_segment"]["suspicious"][0]
        old_dec, old_score, _ = repro.old_v2_decision(
            short_item["v2_reasons"].split("|") if short_item["v2_reasons"] else [],
            short_item["v2_score"],
            short_item["v2_legacy_score"],
        )
        assert old_dec == "accept"
        assert old_score == 1.0
        repro.evaluate_synthetic(cases["block_edge"], fs)
        edge_item = cases["block_edge"]["suspicious"][0]
        old_dec, old_score, _ = repro.old_v2_decision(
            edge_item["v2_reasons"].split("|") if edge_item["v2_reasons"] else [],
            edge_item["v2_score"],
            edge_item["v2_legacy_score"],
        )
        assert old_dec == "review"
        assert old_score == 0.5
    cases125 = {c["name"]: c for c in repro.build_synthetic_cases(125)}
    assert "artificial_125_deleted_peak_10" in cases125
    repro.evaluate_synthetic(cases125["artificial_125_deleted_peak_10"], 125)
    item = cases125["artificial_125_deleted_peak_10"]["suspicious"][0]
    assert item["v2_decision"] == "reject"
    assert "internal_candidate" in item["v2_reasons"]


def test_stream_keeps_emitted_peak_when_overlap_detection_moves(tmp_path, monkeypatch):
    fs = 100
    c = dict(C2, seconds=1, context_s=2)
    x, _ = artificial(fs, 40)
    monkeypatch.setattr(experiment, "read", lambda p, a, b, names: x[a:b])
    monkeypatch.setattr(experiment, "METHODS", ["xqrs"])
    # Из перекрытия второй блок возвращает 1972, хотя записан пик 1979.
    detections = iter([np.array([1800, 1890, 1979]), np.array([172, 283, 369])])
    monkeypatch.setattr(experiment, "detect", lambda *args: next(detections))
    segment = dict(patient="model", path="test", n=len(x), offset=4000, fs=fs)
    experiment.blocks_with_stats((segment, c, tmp_path, "v2_ecg"))
    with gzip.open(tmp_path / "test.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["sample"]) for r in rows] == [5800, 5890, 5979, 6083, 6169]
    assert float(rows[3]["rr_ms"]) == 1040.0


def test_pilot_cannot_replace_threshold_manifest(tmp_path):
    from vkr import __main__ as cli

    root = tmp_path / "study"
    root.mkdir()
    manifest = root / "manifest.json"
    original = json.dumps(
        {"run_id": "study", "input_checksums": {}, "stages": {"threshold": {}}}
    )
    manifest.write_text(original)
    with pytest.raises(SystemExit):
        cli.main(["pilot", "--results-dir", str(root)])
    assert manifest.read_text() == original
    assert not (root / "candidate").exists()


def test_patient_summary_preserves_available_metrics():
    bundle = _load_script("review_bundle.py")
    row = dict(
        patient="p1",
        reference_type="own_clean",
        method="xqrs",
        cut="0.65",
        accepted=3,
        proposed=4,
        wrong="",
    )
    (legacy,) = bundle.patient_summary([row, row])
    assert legacy == dict(
        patient="p1",
        method="xqrs",
        cut="0.65",
        accepted=6,
        proposed=8,
        windows=2,
        wrong="",
    )
    (current,) = bundle.patient_summary(
        [dict(row, issued=3, review=1, review_share=0.25)]
    )
    assert current["issued"] == 3
    assert current["review_share"] == 0.25
    assert current["wrong"] == NO_ESTIMATE
    assert "reject" not in current
