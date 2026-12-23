"""Тесты этапа 2: режимы, пороги, потери, синтетика, MIMIC и выбор порога."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vkr.config import validate_config
from vkr.decision import decide_historical_lowered
from vkr.evaluation_v2 import metrics_from_counts
from vkr.interval_rejection import assess_intervals_multi, rejection_params
from vkr.next_eval import (
    MODES,
    canonical_mode,
    classify_interval,
    evaluate_many_stages,
    evaluate_stages_with_losses,
    labels_for_mode_threshold,
    loss_counts,
    make_regular_ecg,
    masks_from_labels,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/next.json").read_text())
PARAMS = CONFIG["rejection_v2"]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_mode_alias_and_unknown():
    assert canonical_mode("v2") == "v2_auto"
    assert canonical_mode("v2_auto") == "v2_auto"
    for mode in MODES:
        assert canonical_mode(mode) == mode
    with pytest.raises(ValueError):
        canonical_mode("unknown")


def test_historical_lowered_only_borderline():
    assert decide_historical_lowered("accept", (), 0.9, 0.65) == "accept"
    assert (
        decide_historical_lowered("review", ("borderline_score",), 0.70, 0.65)
        == "accept"
    )
    assert (
        decide_historical_lowered("review", ("borderline_score",), 0.60, 0.65)
        == "review"
    )
    assert (
        decide_historical_lowered("review", ("detector_disagreement",), 0.90, 0.65)
        == "review"
    )
    assert (
        decide_historical_lowered(
            "review", ("borderline_score", "detector_disagreement"), 0.90, 0.65
        )
        == "review"
    )
    assert decide_historical_lowered("reject", (), 0.30, 0.65) == "reject"
    assert decide_historical_lowered("review", (), None, 0.65) == "review"
    assert decide_historical_lowered("review", (), 0.70, 0.65) == "review"


def test_labels_for_mode_threshold_and_historical_vs_direct():
    reasons = [
        (),
        ("borderline_score",),
        ("detector_disagreement",),
        ("internal_candidate",),
        ("borderline_score", "detector_disagreement"),
    ]
    scores = [0.80, 0.70, 0.90, 0.90, 0.90]
    no_rej = labels_for_mode_threshold("no_rejection", reasons, scores, PARAMS, 0.0)
    assert list(no_rej) == ["accept"] * len(reasons)
    legacy = labels_for_mode_threshold("legacy", reasons, scores, PARAMS, 0.65)
    assert list(legacy) == ["accept", "accept", "accept", "accept", "accept"]
    legacy_high = labels_for_mode_threshold("legacy", reasons, scores, PARAMS, 0.85)
    assert list(legacy_high) == ["reject", "reject", "accept", "accept", "accept"]
    base = labels_for_mode_threshold("v2_auto", reasons, scores, PARAMS, 0.75)
    assert list(base) == ["accept", "review", "review", "reject", "review"]
    lowered = labels_for_mode_threshold(
        "v2_auto", reasons, scores, PARAMS, 0.65, base_labels=base
    )
    direct = labels_for_mode_threshold("v2_ecg", reasons, scores, PARAMS, 0.65)
    assert list(lowered) == list(direct)
    assert list(lowered) == ["accept", "accept", "review", "reject", "review"]
    # На 0.75 исторический v2_auto и прямой v2_ecg совпадают.
    direct_75 = labels_for_mode_threshold("v2_ecg", reasons, scores, PARAMS, 0.75)
    assert list(base) == list(direct_75)


def test_legacy_none_score_is_review_like_decide_for_mode():
    from vkr.decision import decide_for_mode

    reasons = [(), (), ()]
    scores = [None, 0.70, 0.50]
    labels = labels_for_mode_threshold("legacy", reasons, scores, PARAMS, 0.65)
    assert list(labels) == ["review", "accept", "reject"]
    for score, label in zip(scores, labels):
        direct = decide_for_mode((), score, PARAMS, mode="legacy", threshold=0.65)
        assert label == direct.label
    # Отсутствие оценки не превращается в reject и не даёт максимальную уверенность.
    assert labels[0] == "review"


def test_loss_counts_and_classification():
    assert classify_interval(True, 10.0) == "correct"
    assert classify_interval(True, 50.0) == "correct"
    assert classify_interval(True, 50.1) == "wrong"
    assert classify_interval(False, 10.0) == "unknown"
    assert classify_interval(True, float("nan")) == "unknown"
    ok = np.array([True, True, True, False, True])
    error = np.array([10.0, 80.0, 20.0, 10.0, float("nan")])
    before = np.array([True, True, True, True, True])
    after = np.array([False, False, True, False, False])
    counts = loss_counts(ok, error, before, after)
    assert counts == {"removed": 4, "correct": 1, "wrong": 1, "unknown": 2}


def test_evaluate_many_stages_matches_evaluate_stages_with_losses():
    fs = 100
    x, truth = make_regular_ecg(fs, 20, 75)
    proposals = np.delete(truth, 5)
    from vkr.detection import intervals

    ix, rr = intervals(proposals, x[:, 0], fs)
    labels = np.full(len(ix), "accept", dtype=object)
    labels[0] = "review"
    labels[1] = "reject"
    stages = {"s": masks_from_labels(labels)}
    baseline = {"no_rejection": np.ones(len(ix), dtype=bool)}
    many = evaluate_many_stages(
        truth,
        proposals,
        fs,
        ix,
        rr,
        stages,
        complete=True,
        baseline_keeps=baseline,
    )
    one = evaluate_stages_with_losses(
        truth,
        proposals,
        fs,
        ix,
        rr,
        stages,
        complete=True,
        baseline_keeps=baseline,
    )
    assert many["stages"]["s"]["counts"] == one["stages"]["s"]["counts"]
    assert many["stages"]["s"]["losses"] == one["stages"]["s"]["losses"]
    counts = many["stages"]["s"]["counts"]
    assert counts["issued"] + counts["review"] + counts["reject"] == counts["proposed"]
    metrics = metrics_from_counts(counts)
    assert metrics["coverage"]["denominator"] == len(truth) - 1


def test_regular_ecg_rhythms_and_polarity():
    for bpm in (50, 75, 110):
        x, truth = make_regular_ecg(100, 20, bpm, seed=20261219)
        assert x.shape == (2000, 1)
        assert len(truth) > 5
        assert np.all(np.diff(truth) > 0)
    x1, t1 = make_regular_ecg(100, 20, 75, seed=1)
    x2, t2 = make_regular_ecg(100, 20, 75, seed=2)
    assert not np.array_equal(x1, x2)
    assert np.array_equal(t1, t2)
    xp, _ = make_regular_ecg(100, 20, 75, polarity=-1.0)
    assert np.min(xp) < 0


def test_synthetic_dev_test_waves_disjoint_and_noise_with_correct_peaks():
    run_next = _load_script("run_next.py")
    dev = run_next._synthetic_cases(CONFIG, "dev", 20261219)
    test = run_next._synthetic_cases(CONFIG, "test", 20261220)
    dev_waves = {c["wave_id"] for c in dev}
    test_waves = {c["wave_id"] for c in test}
    assert dev_waves and test_waves
    assert not (dev_waves & test_waves)
    assert {c["x"].tobytes() for c in dev}.isdisjoint(c["x"].tobytes() for c in test)
    # Сигналы dev и test действительно различаются, а не только префиксом wave_id.
    dev_clean = next(
        c
        for c in dev
        if c["case_type"] == "peak_corruption"
        and c["fs"] == 100
        and c["variant"] == "clean"
    )
    test_clean = next(
        c
        for c in test
        if c["case_type"] == "peak_corruption"
        and c["fs"] == 100
        and c["variant"] == "clean"
    )
    assert dev_clean["x"].shape == test_clean["x"].shape
    assert not np.array_equal(dev_clean["x"], test_clean["x"])
    assert not np.array_equal(dev_clean["truth"], test_clean["truth"])
    # Пики и RR на чистом сигнале верны.
    assert np.array_equal(dev_clean["proposals"], dev_clean["truth"])
    assert np.all(np.diff(dev_clean["truth"]) > 0)
    # Помеха есть, но пики известны и верны: RR не должен считаться ошибочным.
    case = next(
        c
        for c in dev
        if c["case_type"] == "waveform_known_peaks"
        and c["fs"] == 100
        and c["variant"] == "flat_1s"
    )
    control = next(
        c
        for c in dev
        if c["case_type"] == "waveform_known_peaks"
        and c["fs"] == 100
        and c["variant"] == "control"
    )
    assert not np.array_equal(case["x"], control["x"])
    assert np.array_equal(case["truth"], control["truth"])
    assert np.array_equal(case["proposals"], case["truth"])
    assert case["start"] is not None and case["stop"] is not None
    assert case["stop"] > case["start"]
    result = run_next.synthetic_process_case(
        (case, CONFIG, [float(v) for v in CONFIG["threshold_grid"]])
    )
    assert result["error"] is None
    no_rej = next(
        r
        for r in result["rows"]
        if r["mode"] == "no_rejection" and r["threshold"] == 0.0
    )
    assert no_rej["corrupted_intervals"] > 0
    assert no_rej["accepted_corrupted"] > 0
    assert no_rej["count_bad"] == 0
    assert no_rej["count_unmatched_accepted"] == 0
    # Полный проход реальным детектором даёт строки, а не падает.
    det_case = next(
        c
        for c in dev
        if c["case_type"] == "detector_full"
        and c["fs"] == 100
        and c["method"] == "neurokit"
        and c["variant"] == "control"
    )
    det = run_next.synthetic_process_case(
        (det_case, CONFIG, [float(v) for v in CONFIG["threshold_grid"]])
    )
    assert det["error"] is None
    assert det["rows"]


def test_synthetic_grid_errors_formula_and_detector_full():
    run_next = _load_script("run_next.py")
    rows = [
        {
            "split": "dev",
            "method": "proposals",
            "case_type": "peak_corruption",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "count_tp": 10,
            "count_fp": 0,
            "count_fn": 0,
            "count_proposed": 10,
            "count_issued": 8,
            "count_matched": 8,
            "count_reference": 10,
            "count_absolute_ms": 0.0,
            "count_bad": 1,
            "count_unmatched_accepted": 1,
            "count_review": 1,
            "count_reject": 1,
            "count_breaks": 0,
            "count_complete": True,
            "accepted_corrupted": 0,
        },
        {
            "split": "dev",
            "method": "proposals",
            "case_type": "waveform_known_peaks",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "count_tp": 10,
            "count_fp": 0,
            "count_fn": 0,
            "count_proposed": 10,
            "count_issued": 8,
            "count_matched": 8,
            "count_reference": 10,
            "count_absolute_ms": 0.0,
            "count_bad": 0,
            "count_unmatched_accepted": 0,
            "count_review": 1,
            "count_reject": 1,
            "count_breaks": 0,
            "count_complete": True,
            "accepted_corrupted": 3,
        },
        {
            "split": "dev",
            "method": "neurokit",
            "case_type": "detector_full",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "count_tp": 10,
            "count_fp": 0,
            "count_fn": 0,
            "count_proposed": 10,
            "count_issued": 8,
            "count_matched": 8,
            "count_reference": 10,
            "count_absolute_ms": 0.0,
            "count_bad": 2,
            "count_unmatched_accepted": 1,
            "count_review": 1,
            "count_reject": 1,
            "count_breaks": 0,
            "count_complete": True,
            "accepted_corrupted": 5,
        },
    ]
    grid = run_next._synthetic_grid(rows, "dev")
    proposals = next(r for r in grid if r["method"] == "proposals")
    assert proposals["wrong_num_peak"] == 2
    assert proposals["accepted_corrupted_wave"] == 3
    # Пересечение с маской помехи — диагностика, а не ошибка RR.
    assert proposals["errors"] == 2
    assert proposals["rr_errors"] == 2
    assert proposals["representation"] == "proposals"
    detector = next(r for r in grid if r["method"] == "neurokit")
    assert detector["wrong_num_peak"] == 3
    assert detector["accepted_corrupted_wave"] == 5
    assert detector["errors"] == 3
    assert detector["rr_errors"] == 3
    assert detector["representation"] == "detector_full"


def test_threshold_selection_tie_break_and_method_filter():
    run_next = _load_script("run_next.py")
    rows = [
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "errors": 5,
            "coverage": 0.90,
        },
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.75,
            "errors": 5,
            "coverage": 0.90,
        },
        {
            "method": "proposals",
            "mode": "legacy",
            "threshold": 0.65,
            "errors": 5,
            "coverage": 0.90,
        },
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.60,
            "errors": 5,
            "coverage": 0.80,
        },
        {
            "method": "neurokit",
            "mode": "v2_ecg",
            "threshold": 0.60,
            "errors": 0,
            "coverage": 0.95,
        },
    ]
    tie_break = CONFIG["protocol"]["tie_break"]
    mode_order = ["no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto"]
    selected = run_next._select_threshold(rows, 0.85, tie_break, mode_order)
    assert selected is not None
    assert selected["method"] == "proposals"
    # При равенстве errors/coverage/threshold побеждает более ранний режим.
    assert selected["mode"] == "legacy"
    assert selected["threshold"] == 0.65
    # При равных errors/coverage/threshold побеждает более ранний режим.
    rows2 = [
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "errors": 5,
            "coverage": 0.90,
        },
        {
            "method": "proposals",
            "mode": "legacy",
            "threshold": 0.65,
            "errors": 5,
            "coverage": 0.90,
        },
    ]
    selected2 = run_next._select_threshold(rows2, 0.85, tie_break, mode_order)
    assert selected2 is not None and selected2["mode"] == "legacy"
    # Более высокое покрытие при равных ошибках важнее порога.
    rows3 = [
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "errors": 5,
            "coverage": 0.90,
        },
        {
            "method": "proposals",
            "mode": "v2_ecg",
            "threshold": 0.75,
            "errors": 5,
            "coverage": 0.92,
        },
    ]
    selected3 = run_next._select_threshold(rows3, 0.85, tie_break, mode_order)
    assert selected3 is not None and selected3["threshold"] == 0.75
    # Полный проход детектором выбирается отдельно от proposals.
    detector = run_next._select_threshold(
        rows, 0.85, tie_break, mode_order, representation="detector_full"
    )
    assert detector is not None
    assert detector["method"] == "neurokit"
    assert detector["threshold"] == 0.60
    assert detector["errors"] == 0


def test_mimic_aggregate_deduplicates_windows_and_excludes_ppg_only(tmp_path):
    run_next = _load_script("run_next.py")
    parts = tmp_path / "parts"
    parts.mkdir()
    fields = [
        "split",
        "patient",
        "record",
        "kind",
        "variant",
        "target",
        "level",
        "method",
        "mode",
        "threshold",
        "version",
        "rejection_mode",
        "ppg_mode",
        "n_windows",
        "n_scenarios",
        "ppg_ok_scenarios",
        "ppg_available_intervals",
        "ppg_influenced_intervals",
        "ppg_interval_count",
        "count_tp",
        "count_fp",
        "count_fn",
        "count_proposed",
        "count_issued",
        "count_matched",
        "count_reference",
        "count_absolute_ms",
        "count_bad",
        "count_unmatched_accepted",
        "count_review",
        "count_reject",
        "count_breaks",
        "loss_vs_no_rejection_removed",
        "loss_vs_no_rejection_correct",
        "loss_vs_no_rejection_wrong",
        "loss_vs_no_rejection_unknown",
        "accepted_own_clean_correct",
        "accepted_own_clean_wrong",
        "accepted_own_clean_unknown",
    ]
    base = {
        "split": "dev",
        "patient": "p1",
        "kind": "contact",
        "variant": "dropout",
        "level": 0.25,
        "method": "neurokit",
        "mode": "v2_ecg",
        "threshold": 0.65,
        "version": "v2",
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "n_windows": 2,
        "n_scenarios": 2,
        "ppg_ok_scenarios": 0,
        "ppg_available_intervals": 0,
        "ppg_influenced_intervals": 0,
        "ppg_interval_count": 0,
        "count_tp": 10,
        "count_fp": 0,
        "count_fn": 0,
        "count_proposed": 10,
        "count_issued": 8,
        "count_matched": 8,
        "count_reference": 10,
        "count_absolute_ms": 0.0,
        "count_bad": 0,
        "count_unmatched_accepted": 0,
        "count_review": 1,
        "count_reject": 1,
        "count_breaks": 0,
        "loss_vs_no_rejection_removed": 2,
        "loss_vs_no_rejection_correct": 2,
        "loss_vs_no_rejection_wrong": 0,
        "loss_vs_no_rejection_unknown": 0,
        "accepted_own_clean_correct": 8,
        "accepted_own_clean_wrong": 0,
        "accepted_own_clean_unknown": 0,
    }
    rows = []
    for record in ("r1", "r2"):
        for target in ("ecg", "ppg"):
            row = dict(base)
            row["record"] = record
            row["target"] = target
            rows.append(row)
    for record in ("r1", "r2"):
        with (parts / f"agg_{record}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                if row["record"] == record:
                    writer.writerow(row)
    overall = run_next._mimic_aggregate_from_parts(
        tmp_path,
        ["method", "mode", "threshold", "version", "rejection_mode", "ppg_mode"],
    )
    assert len(overall) == 1
    assert int(overall[0]["n_windows"]) == 4
    assert int(overall[0]["n_scenarios"]) == 4
    by_target = run_next._mimic_aggregate_from_parts(
        tmp_path,
        ["target", "method", "mode", "threshold"],
        exclude_ppg_only=False,
    )
    assert {r["target"] for r in by_target} == {"ecg", "ppg"}
    assert all(int(r["n_windows"]) == 4 for r in by_target)


def test_long_aggregate_sums_and_shares():
    run_next = _load_script("run_next.py")
    rows = [
        {
            "patient": "p1",
            "record": "r1",
            "split": "dev",
            "segment": "s1",
            "method": "neurokit",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "version": "v2",
            "rejection_mode": "v2_ecg",
            "ppg_mode": "off",
            "proposed": 10,
            "accept": 6,
            "review": 3,
            "reject": 1,
            "ppg_available_intervals": 0,
            "ppg_influenced_intervals": 0,
            "ppg_interval_count": 0,
        },
        {
            "patient": "p1",
            "record": "r1",
            "split": "dev",
            "segment": "s2",
            "method": "neurokit",
            "mode": "v2_ecg",
            "threshold": 0.65,
            "version": "v2",
            "rejection_mode": "v2_ecg",
            "ppg_mode": "off",
            "proposed": 20,
            "accept": 12,
            "review": 6,
            "reject": 2,
            "ppg_available_intervals": 0,
            "ppg_influenced_intervals": 0,
            "ppg_interval_count": 0,
        },
    ]
    agg = run_next._aggregate_long_rows(
        rows,
        ["method", "mode", "threshold", "version", "rejection_mode", "ppg_mode"],
    )
    assert len(agg) == 1
    row = agg[0]
    assert row["proposed"] == 30
    assert row["accept"] == 18
    assert row["review"] == 9
    assert row["reject"] == 3
    assert row["n_segments"] == 2
    assert row["n_records"] == 1
    assert row["accept_share"] == pytest.approx(0.6)


def test_prepare_run_dir_refuses_completed_without_force(tmp_path):
    run_next = _load_script("run_next.py")
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(json.dumps({"status": "ok"}))
    with pytest.raises(SystemExit):
        run_next._prepare_run_dir(tmp_path, "r1", force=False)
    assert run_next._prepare_run_dir(tmp_path, "r1", force=True) == run_dir
    assert run_next._prepare_run_dir(tmp_path, "r2", force=False) == tmp_path / "r2"


def test_manifest_commands_relative_and_stage_timings(tmp_path):
    run_next = _load_script("run_next.py")
    command = run_next._relative_command(
        [
            str(ROOT / ".venv/bin/python"),
            "scripts/run_next.py",
            "threshold",
            "--config",
            str(ROOT / "configs/next.json"),
            "--data",
            str(ROOT.parent / "data"),
        ]
    )
    assert command[0] == ".venv/bin/python"
    assert command[4] == "configs/next.json"
    assert command[6] == "../data"
    assert all(not token.startswith("/") for token in command)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_path = ROOT / "configs/next.json"
    protocol_path = ROOT / "docs/experiment-protocol-next.md"
    config = json.loads(config_path.read_text())
    stage_timings = {
        "apnea": {
            "status": "ok",
            "started_at": "2026-12-20T10:00:00+00:00",
            "finished_at": "2026-12-20T10:01:00+00:00",
            "elapsed_s": 60.0,
            "processing_mode": "process_pool",
            "command": command,
        },
        "threshold": {
            "status": "ok",
            "started_at": "2026-12-20T10:02:00+00:00",
            "finished_at": "2026-12-20T10:02:01+00:00",
            "elapsed_s": 1.0,
            "processing_mode": "serial",
            "command": command,
        },
    }
    run_next._write_manifest(
        run_dir,
        run_id="r1",
        config_path=config_path,
        protocol_path=protocol_path,
        config=config,
        stages={"apnea": {"status": "ok"}, "threshold": {"status": "ok"}},
        started_at="2026-12-20T10:00:00+00:00",
        old_before="abc",
        old_after="abc",
        status="ok",
        commands=[command, command],
        stage_timings=stage_timings,
        processing_modes={"apnea": "process_pool", "threshold": "serial"},
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["commands"] == [command, command]
    assert manifest["command"] == command
    assert manifest["started_at"] == "2026-12-20T10:00:00+00:00"
    assert manifest["finished_at"] == "2026-12-20T10:02:01+00:00"
    assert manifest["processing_mode"] == "mixed"
    assert manifest["processing_modes"]["threshold"] == "serial"
    assert manifest["stage_timings"]["threshold"]["processing_mode"] == "serial"
    assert all(
        not token.startswith("/") for item in manifest["commands"] for token in item
    )


def test_next_run_validator_if_present():
    run_dir = ROOT / "results/next/20261220-next"
    if not run_dir.exists():
        pytest.skip("Полный прогон этапа 2 ещё не выполнен")
    validator = _load_script("validate_results.py")
    validator.validate_next(run_dir)


def test_full_synthetic_supplies_other_detector_and_stops_on_failure(
    monkeypatch, tmp_path
):
    runner = _load_script("run_next.py")
    x, truth = make_regular_ecg(100, 30, 75, seed=10)
    case = dict(
        split="dev",
        wave_id="trial",
        case_type="detector_full",
        kind="rhythm",
        variant="regular",
        level=0,
        target="ecg",
        method="neurokit",
        detect_method="neurokit",
        fs=100,
        x=x,
        truth=truth,
        proposals=None,
        start=0,
        stop=len(x),
    )
    different = np.delete(truth, 8)
    monkeypatch.setattr(
        runner,
        "detect",
        lambda signal, fs, method: different if method == "neurokit" else truth,
    )
    original = runner._assess_core
    passed = []

    def spy(*args, **kwargs):
        passed.append(kwargs["other_peaks"])
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_assess_core", spy)
    runner.synthetic_process_case((case, CONFIG, CONFIG["threshold_grid"]))
    assert len(passed) == 1 and np.array_equal(passed[0], truth)
    manual = dict(
        case, case_type="peak_corruption", method="proposals", proposals=different
    )
    runner.synthetic_process_case((manual, CONFIG, CONFIG["threshold_grid"]))
    assert passed[-1] is None

    def fail(*args):
        raise ValueError("нет результата детектора")

    monkeypatch.setattr(runner, "detect", fail)
    monkeypatch.setattr(runner, "_synthetic_cases", lambda *args: [case])
    with pytest.raises(RuntimeError, match="Сбой детектора"):
        runner.run_synthetic(CONFIG, tmp_path / "synthetic", workers=1)
    with pytest.raises(ValueError, match="сбоя детектора"):
        runner.run_threshold(CONFIG, tmp_path)


def test_frozen_config_is_executable_and_tampering_is_rejected(tmp_path):
    runner = _load_script("run_next.py")
    validator = _load_script("validate_results.py")
    selected = {"method": "neurokit", "mode": "v2_ecg", "threshold": 0.6}
    execution = runner._execution_config(CONFIG, selected)
    assert execution["rejection_v2"]["accept_threshold"] == 0.6
    assert CONFIG["rejection_v2"]["accept_threshold"] == 0.75
    assert execution["detectors"] == ["xqrs", "neurokit"]
    path = tmp_path / "frozen_config.json"
    runner.write_json(path, execution)
    manifest = dict(
        execution_config=path.name,
        execution_sha256=runner.sha256_file(path),
        threshold=0.6,
    )
    frozen = {**manifest, **execution}
    validator._check_execution_config(tmp_path, manifest, frozen, selected, CONFIG)
    execution["rejection_v2"]["accept_threshold"] = 0.75
    runner.write_json(path, execution)
    with pytest.raises(ValueError, match="сумма"):
        validator._check_execution_config(tmp_path, manifest, frozen, selected, CONFIG)
    manifest["execution_sha256"] = frozen["execution_sha256"] = runner.sha256_file(path)
    with pytest.raises(ValueError, match="порог"):
        validator._check_execution_config(tmp_path, manifest, frozen, selected, CONFIG)


def test_ppg_changes_count_decisions_at_current_cut():
    runner = _load_script("run_next.py")
    ecg = np.array(["accept", "review", "reject"])
    ppg = np.array(["review", "review", "reject"])
    assert runner._ppg_changes(ecg, ppg, [True, True, True]) == 1
    with pytest.raises(ValueError, match="локальной"):
        runner._ppg_changes(ecg, ppg, [False, True, True])


def test_run_dir_allows_new_stage_only(tmp_path):
    runner = _load_script("run_next.py")
    root = tmp_path / "run"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps({"status": "ok", "stages": {"synthetic": {}}})
    )
    assert (
        runner._prepare_run_dir(tmp_path, "run", force=False, stage="threshold") == root
    )
    for run_id in ("run", "../run", ".", ""):
        with pytest.raises(SystemExit):
            runner._prepare_run_dir(tmp_path, run_id, force=False, stage="synthetic")


def test_assess_by_end_and_interval_scores_fallback(monkeypatch):
    runner = _load_script("run_next.py")
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=1)
    core, by_end_ecg, by_end_ppg = runner._assess_by_end(
        x, truth, fs, CONFIG, other_peaks=None, ppg_ok=False
    )
    assert by_end_ppg is by_end_ecg
    assert list(by_end_ecg) == [int(item.end) for item in core]
    ends = [int(item.end) for item in core][:2] + [10**9]
    scores = runner._interval_scores(ends, by_end_ecg, by_end_ppg, ppg_ok=False)
    assert scores.reasons_ecg[-1] == ("insufficient_context",)
    assert scores.scores_ecg[-1] is None
    assert scores.reasons_ppg[-1] == ("insufficient_context",)
    assert scores.scores_ppg[-1] is None
    assert scores.ppg_available_flags == [False] * len(ends)
    # Второй детектор передаётся как есть: пустой массив и None различаются.
    passed = []
    original = runner._assess_core

    def spy(*args, **kwargs):
        passed.append(kwargs["other_peaks"])
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "_assess_core", spy)
    empty = np.array([], dtype=int)
    runner._assess_by_end(x, truth, fs, CONFIG, other_peaks=empty, ppg_ok=False)
    runner._assess_by_end(x, truth, fs, CONFIG, other_peaks=None, ppg_ok=False)
    assert passed[0] is empty
    assert passed[1] is None


def test_labels_by_stage_matches_direct_calls():
    runner = _load_script("run_next.py")
    scores = runner._IntervalScores(
        reasons_ecg=[(), ("borderline_score",), ("internal_candidate",), ()],
        scores_ecg=[0.80, 0.70, 0.40, 0.80],
        reasons_ppg=[(), ("borderline_score",), ("internal_candidate",), ()],
        scores_ppg=[0.85, 0.66, 0.40, 0.62],
        ppg_available_flags=[True, True, False, True],
    )
    legacy = [0.9, 0.6, 0.3, 0.9]
    grid = [0.6, 0.65, 0.75]
    for ppg_ok in (False, True):
        labels = runner._labels_by_stage(scores, legacy, PARAMS, grid, ppg_ok=ppg_ok)
        assert list(labels) == [
            ("no_rejection", 0.0),
            ("legacy", 0.6),
            ("legacy", 0.65),
            ("legacy", 0.75),
            ("v2_ecg", 0.6),
            ("v2_ecg", 0.65),
            ("v2_ecg", 0.75),
            ("v2_ppg", 0.6),
            ("v2_ppg", 0.65),
            ("v2_ppg", 0.75),
            ("v2_auto", 0.6),
            ("v2_auto", 0.65),
            ("v2_auto", 0.75),
        ]
        reasons_v2 = scores.reasons_ppg if ppg_ok else scores.reasons_ecg
        scores_v2 = scores.scores_ppg if ppg_ok else scores.scores_ecg
        base_auto = labels_for_mode_threshold(
            "v2_auto",
            reasons_v2,
            scores_v2,
            PARAMS,
            0.75,
            ppg_requested=ppg_ok,
            ppg_available=ppg_ok,
            ppg_influenced=ppg_ok,
        )
        for t in grid:
            assert list(labels[("legacy", t)]) == list(
                labels_for_mode_threshold(
                    "legacy", scores.reasons_ecg, legacy, PARAMS, t
                )
            )
            assert list(labels[("v2_ecg", t)]) == list(
                labels_for_mode_threshold(
                    "v2_ecg", scores.reasons_ecg, scores.scores_ecg, PARAMS, t
                )
            )
            assert list(labels[("v2_ppg", t)]) == list(
                labels_for_mode_threshold(
                    "v2_ppg",
                    scores.reasons_ppg,
                    scores.scores_ppg,
                    PARAMS,
                    t,
                    ppg_requested=True,
                    ppg_available=ppg_ok,
                    ppg_influenced=ppg_ok,
                )
            )
            assert list(labels[("v2_auto", t)]) == list(
                labels_for_mode_threshold(
                    "v2_auto",
                    reasons_v2,
                    scores_v2,
                    PARAMS,
                    t,
                    base_labels=base_auto,
                    ppg_requested=ppg_ok,
                    ppg_available=ppg_ok,
                    ppg_influenced=ppg_ok,
                )
            )
    # При доступном PPG четвёртый интервал (ЭКГ 0,80, PPG 0,62) уходит в review.
    labels_ppg = runner._labels_by_stage(scores, legacy, PARAMS, grid, ppg_ok=True)
    assert labels_ppg[("v2_ecg", 0.65)][3] == "accept"
    assert labels_ppg[("v2_ppg", 0.65)][3] == "review"
    assert labels_ppg[("v2_auto", 0.65)][3] == "review"
    # При недоступном PPG окно by_end_ppg = by_end_ecg: причины и баллы PPG
    # совпадают с ЭКГ, и v2_ppg/v2_auto возвращаются к решению по ЭКГ.
    fallback = runner._IntervalScores(
        reasons_ecg=scores.reasons_ecg,
        scores_ecg=scores.scores_ecg,
        reasons_ppg=scores.reasons_ecg,
        scores_ppg=scores.scores_ecg,
        ppg_available_flags=[False, False, False, False],
    )
    labels_fallback = runner._labels_by_stage(
        fallback, legacy, PARAMS, grid, ppg_ok=False
    )
    assert labels_fallback[("v2_ppg", 0.65)][3] == "accept"
    assert labels_fallback[("v2_auto", 0.65)][3] == "accept"
    assert list(labels_fallback[("v2_ppg", 0.65)]) == list(
        labels_fallback[("v2_ecg", 0.65)]
    )


def test_labels_by_stage_ppg_fallback_when_unavailable():
    runner = _load_script("run_next.py")
    reasons = [(), ("borderline_score",), ("internal_candidate",)]
    scores = [0.80, 0.70, 0.40]
    interval_scores = runner._IntervalScores(
        reasons_ecg=reasons,
        scores_ecg=scores,
        reasons_ppg=reasons,
        scores_ppg=scores,
        ppg_available_flags=[False, False, False],
    )
    grid = [0.6, 0.65, 0.75]
    labels = runner._labels_by_stage(
        interval_scores, [0.9, 0.6, 0.3], PARAMS, grid, ppg_ok=False
    )
    for t in grid:
        assert list(labels[("v2_ppg", t)]) == list(labels[("v2_ecg", t)])
        assert (
            runner._ppg_changes(
                labels[("v2_ecg", t)],
                labels[("v2_ppg", t)],
                [False, False, False],
            )
            == 0
        )


def test_chunk_ends_half_open_boundary():
    runner = _load_script("run_next.py")
    core = [SimpleNamespace(end=end) for end in (90, 100, 110, 200)]
    # Правый пик на границе принадлежит следующему блоку.
    assert runner._chunk_ends(core, 100, 200) == [100, 110]


def test_select_window_peaks_control_ppg_and_cache(monkeypatch):
    runner = _load_script("run_next.py")
    y = np.zeros((100, 2))
    calls = []

    def fake_detect(signal, fs, method):
        calls.append(method)
        if method == "xqrs":
            return np.array([10, 50, 90])
        return np.array([12, 52, 92])

    monkeypatch.setattr(runner, "detect", fake_detect)
    clean_peaks: dict[str, np.ndarray] = {}
    ecg_cache: dict = {}
    control = runner._WindowVariant(
        kind="control", variant="control", target="ecg", level=0.0
    )
    peaks = runner._select_window_peaks(y, 100, control, clean_peaks, ecg_cache)
    assert set(clean_peaks) == {"xqrs", "neurokit"}
    assert np.array_equal(clean_peaks["xqrs"], peaks["xqrs"])
    assert clean_peaks["xqrs"] is not peaks["xqrs"]
    ppg = runner._WindowVariant(
        kind="contact", variant="dropout", target="ppg", level=0.25
    )
    calls.clear()
    peaks_ppg = runner._select_window_peaks(y, 100, ppg, clean_peaks, ecg_cache)
    assert calls == []
    assert np.array_equal(peaks_ppg["xqrs"], clean_peaks["xqrs"])
    assert peaks_ppg["xqrs"] is not clean_peaks["xqrs"]
    ecg_cache[("contact", 0.25, "dropout")] = (
        y[:, 0].copy(),
        {"xqrs": np.array([1, 2]), "neurokit": np.array([3, 4])},
        {},
    )
    both = runner._WindowVariant(
        kind="contact", variant="dropout", target="both", level=0.25
    )
    peaks_both = runner._select_window_peaks(y, 100, both, clean_peaks, ecg_cache)
    assert calls == []
    assert np.array_equal(peaks_both["xqrs"], np.array([1, 2]))


def test_window_main_rows_order_and_columns():
    runner = _load_script("run_next.py")
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=3)
    y = np.column_stack([x[:, 0], x[:, 0]])
    peaks = {"xqrs": truth, "neurokit": truth}
    clean_peaks = {"xqrs": truth.copy(), "neurokit": truth.copy()}
    grid = [0.6, 0.65, 0.75]
    result = runner._evaluate_window_method(
        "neurokit", y, peaks, clean_peaks, fs, CONFIG, PARAMS, grid, ppg_ok=False
    )
    meta = {
        "patient": "p1",
        "record": "r1",
        "split": "dev",
        "third": "1",
        "category": "contact",
        "segment": "s1",
        "start": "0",
    }
    variant = runner._WindowVariant(
        kind="control", variant="control", target="ecg", level=0.0
    )
    rows = runner._window_main_rows(meta, "r1_s1_0", fs, variant, result, CONFIG)
    assert [(r["mode"], r["threshold"]) for r in rows] == [
        ("no_rejection", 0.0),
        ("legacy", 0.65),
        ("v2_ecg", 0.65),
        ("v2_ppg", 0.65),
        ("v2_auto", 0.65),
    ]
    assert list(rows[0])[:16] == [
        "window_id",
        "patient",
        "record",
        "split",
        "third",
        "category",
        "segment",
        "start",
        "fs",
        "kind",
        "variant",
        "target",
        "level",
        "method",
        "mode",
        "threshold",
    ]
    assert rows[0]["in_overall_ecg"] is True
    assert rows[0]["ppg_interval_count"] == 0
    assert rows[0]["n_intervals"] == result.n_intervals
    assert result.n_intervals > 0


def test_window_accumulates_060_and_writes_065_diagnostics():
    runner = _load_script("run_next.py")
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=3)
    p = int(truth[4])
    x[p - 12 : p + 12, 0] *= 0.194
    y = np.column_stack([x[:, 0], x[:, 0]])
    peaks = {"xqrs": truth, "neurokit": truth}
    clean_peaks = {"xqrs": truth.copy(), "neurokit": truth.copy()}
    grid = [float(v) for v in CONFIG["threshold_grid"]]
    params = rejection_params(CONFIG)
    result = runner._evaluate_window_method(
        "neurokit", y, peaks, clean_peaks, fs, CONFIG, params, grid, ppg_ok=False
    )
    direct = assess_intervals_multi(
        y, truth, fs, CONFIG, [0.60, 0.65], other_peaks=truth, ppg_ok=False
    )
    direct_issued = {
        t: sum(1 for item in items if item.decision.label == "accept")
        for t, items in direct.items()
    }
    acc: dict = {}
    meta = {
        "patient": "p1",
        "record": "r1",
        "split": "dev",
        "third": "1",
        "category": "contact",
        "segment": "s1",
        "start": "0",
    }
    variant = runner._WindowVariant(
        kind="control", variant="control", target="ecg", level=0.0
    )
    runner._accumulate_window_method(acc, meta, "r1_s1_0", variant, result, CONFIG)
    rows = runner._mimic_aggregate_rows(
        acc,
        [
            "split",
            "patient",
            "record",
            "category",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    issued = {
        float(r["threshold"]): int(r["count_issued"])
        for r in rows
        if r["method"] == "neurokit" and r["mode"] == "v2_ecg"
    }
    assert 0.60 in issued
    assert issued[0.60] == direct_issued[0.60]
    assert issued[0.65] == direct_issued[0.65]
    main_rows = runner._window_main_rows(meta, "r1_s1_0", fs, variant, result, CONFIG)
    assert [(r["mode"], r["threshold"]) for r in main_rows] == [
        ("no_rejection", 0.0),
        ("legacy", 0.65),
        ("v2_ecg", 0.65),
        ("v2_ppg", 0.65),
        ("v2_auto", 0.65),
    ]
    v2_ecg = next(r for r in main_rows if r["mode"] == "v2_ecg")
    assert int(v2_ecg["count_issued"]) == direct_issued[0.65]


def _long_segment_job(tmp_path, truth, *, offset=5000, n=1000, fs=100, scores=None):
    if scores is None:
        scores = ["0.9"] * len(truth)
    assert len(scores) == len(truth)
    stream = tmp_path / "s1.csv.gz"
    with gzip.open(stream, "wt", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["method", "sample", "score"])
        writer.writeheader()
        for method in ("xqrs", "neurokit"):
            for sample, score in zip(truth, scores):
                writer.writerow(
                    {"method": method, "sample": int(sample) + offset, "score": score}
                )
    seg = {
        "fs": str(fs),
        "n": str(n),
        "offset": str(offset),
        "segment": "s1",
        "record": "r1",
        "patient": "p000107",
        "path": str(tmp_path / "signal.npy"),
    }
    return seg


def _run_long_segment(monkeypatch, tmp_path, truth, scores=None, *, chunk_s=2.9):
    # Пики make_regular_ecg(fs=100, 10, 75) идут с шагом 80 от 50:
    # 50, 130, 210, 290, ... При chunk_s=2.9 (chunk_n=290) граница блока
    # приходится ровно на пик 290, а пары 210->290, 530->610, 850->930
    # проходят через стыки; контекст 1 с (100 отсчётов) держит левый пик
    # пары в окне чтения.
    runner = _load_script("run_next.py")
    fs = 100
    x, _ = make_regular_ecg(fs, 10, 75, seed=4)
    y = np.column_stack([x[:, 0], x[:, 0]])
    monkeypatch.setattr(
        runner, "read", lambda path, start, stop, channels: y[start:stop]
    )
    monkeypatch.setattr(
        runner, "quality", lambda *args, **kwargs: {"category": "noisy"}
    )

    def fake_core(signal, peaks, fs_, config, **kwargs):
        items = [
            SimpleNamespace(
                end=int(peaks[i + 1]),
                reasons=(),
                score=0.9,
                ppg_available=False,
                legacy_score=None,
            )
            for i in range(len(peaks) - 1)
        ]
        return items, None

    monkeypatch.setattr(runner, "_assess_core", fake_core)
    seg = _long_segment_job(tmp_path, truth, scores=scores)
    return runner.long_process_segment(
        (seg, CONFIG, str(tmp_path), [0.65, 0.75], chunk_s, 1)
    )


def _legacy_scores(truth):
    cycle = ["0.9", "0.7", "0.5", ""]
    return [cycle[(j - 1) % 4] for j in range(len(truth))]


def test_long_segment_boundary_offset_and_no_double_count(monkeypatch, tmp_path):
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=4)
    result = _run_long_segment(monkeypatch, tmp_path, truth, _legacy_scores(truth))
    assert result["skipped"] == ""
    rows = {
        (r["method"], r["mode"], r["threshold"]): r
        for r in result["rows"]
        if r["method"] == "xqrs"
    }
    no_rej = rows[("xqrs", "no_rejection", 0.0)]
    # Каждый правый пик, кроме первого, учтён ровно один раз, несмотря на блоки.
    assert no_rej["proposed"] == len(truth) - 1
    assert no_rej["accept"] == no_rej["proposed"]
    # Баллы v1 берутся из потока по абсолютному отсчёту offset + read_start + end.
    # 12 пиков truth дают 11 правых пиков: баллы 0.9/0.7/0.5 по 3 и "" дважды.
    legacy_65 = rows[("xqrs", "legacy", 0.65)]
    assert legacy_65["proposed"] == len(truth) - 1
    assert legacy_65["accept"] == 6
    assert legacy_65["reject"] == 3
    assert legacy_65["review"] == 2
    legacy_75 = rows[("xqrs", "legacy", 0.75)]
    assert legacy_75["accept"] == 3
    assert legacy_75["reject"] == 6
    assert legacy_75["review"] == 2
    # PPG недоступен: решения v2_ppg совпадают с ЭКГ, влияния PPG нет.
    ppg_row = rows[("xqrs", "v2_ppg", 0.65)]
    assert ppg_row["ppg_available_intervals"] == 0
    assert ppg_row["ppg_influenced_intervals"] == 0
    assert ppg_row["accept"] == rows[("xqrs", "v2_ecg", 0.65)]["accept"]


def test_long_segment_missing_peak_counted_once(monkeypatch, tmp_path):
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=5)
    result = _run_long_segment(monkeypatch, tmp_path, np.delete(truth, 5))
    no_rej = next(
        r
        for r in result["rows"]
        if r["method"] == "xqrs"
        and r["mode"] == "no_rejection"
        and r["threshold"] == 0.0
    )
    # Пропущенный пик убирает один интервал, соседние не задваиваются.
    assert no_rej["proposed"] == len(truth) - 2
    assert no_rej["accept"] == no_rej["proposed"]


def test_window_close_thresholds_do_not_collide():
    runner = _load_script("run_next.py")
    config = json.loads(json.dumps(CONFIG))
    grid = sorted([float(v) for v in config["threshold_grid"]] + [0.604])
    config["threshold_grid"] = grid
    validate_config(config)
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=3)
    p = int(truth[4])
    x[p - 12 : p + 12, 0] *= 0.194
    y = np.column_stack([x[:, 0], x[:, 0]])
    peaks = {"xqrs": truth, "neurokit": truth}
    clean_peaks = {"xqrs": truth.copy(), "neurokit": truth.copy()}
    params = rejection_params(config)
    result = runner._evaluate_window_method(
        "neurokit", y, peaks, clean_peaks, fs, config, params, grid, ppg_ok=False
    )
    direct = assess_intervals_multi(
        y, truth, fs, config, [0.60, 0.604], other_peaks=truth, ppg_ok=False
    )
    direct_issued = {
        t: sum(1 for item in items if item.decision.label == "accept")
        for t, items in direct.items()
    }
    assert direct_issued[0.60] == 11
    assert direct_issued[0.604] == 9
    acc: dict = {}
    meta = {
        "patient": "p1",
        "record": "r1",
        "split": "dev",
        "third": "1",
        "category": "contact",
        "segment": "s1",
        "start": "0",
    }
    variant = runner._WindowVariant(
        kind="control", variant="control", target="ecg", level=0.0
    )
    runner._accumulate_window_method(acc, meta, "r1_s1_0", variant, result, config)
    rows = runner._mimic_aggregate_rows(
        acc,
        [
            "split",
            "patient",
            "record",
            "category",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    issued = {
        float(r["threshold"]): int(r["count_issued"])
        for r in rows
        if r["method"] == "neurokit" and r["mode"] == "v2_ecg"
    }
    assert issued[0.60] == direct_issued[0.60]
    assert issued[0.604] == direct_issued[0.604]


def test_window_close_thresholds_065_and_0654_diagnostics():
    runner = _load_script("run_next.py")
    config2 = json.loads(json.dumps(CONFIG))
    grid2 = sorted([float(v) for v in config2["threshold_grid"]] + [0.654])
    config2["threshold_grid"] = grid2
    validate_config(config2)
    fs = 100
    x, truth = make_regular_ecg(fs, 10, 75, seed=3)
    p = int(truth[4])
    x[p - 12 : p + 12, 0] *= 0.194
    y = np.column_stack([x[:, 0], x[:, 0]])
    peaks = {"xqrs": truth, "neurokit": truth}
    clean_peaks = {"xqrs": truth.copy(), "neurokit": truth.copy()}
    params = rejection_params(config2)
    result = runner._evaluate_window_method(
        "neurokit", y, peaks, clean_peaks, fs, config2, params, grid2, ppg_ok=False
    )
    direct = assess_intervals_multi(
        y, truth, fs, config2, [0.65, 0.654], other_peaks=truth, ppg_ok=False
    )
    direct_issued = {
        t: sum(1 for item in items if item.decision.label == "accept")
        for t, items in direct.items()
    }
    meta = {
        "patient": "p1",
        "record": "r1",
        "split": "dev",
        "third": "1",
        "category": "contact",
        "segment": "s1",
        "start": "0",
    }
    variant = runner._WindowVariant(
        kind="control", variant="control", target="ecg", level=0.0
    )
    main_rows = runner._window_main_rows(meta, "r1_s1_0", fs, variant, result, config2)
    assert [(r["mode"], r["threshold"]) for r in main_rows] == [
        ("no_rejection", 0.0),
        ("legacy", 0.65),
        ("v2_ecg", 0.65),
        ("v2_ppg", 0.65),
        ("v2_auto", 0.65),
    ]
    v2_ecg = next(r for r in main_rows if r["mode"] == "v2_ecg")
    assert int(v2_ecg["count_issued"]) == direct_issued[0.65]
    acc: dict = {}
    runner._accumulate_window_method(acc, meta, "r1_s1_0", variant, result, config2)
    rows = runner._mimic_aggregate_rows(
        acc,
        [
            "split",
            "patient",
            "record",
            "category",
            "kind",
            "variant",
            "target",
            "level",
            "method",
            "mode",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
        ],
    )
    issued = {
        float(r["threshold"]): int(r["count_issued"])
        for r in rows
        if r["method"] == "neurokit" and r["mode"] == "v2_ecg"
    }
    assert 0.65 in issued
    assert 0.654 in issued
    assert issued[0.65] == direct_issued[0.65]
    assert issued[0.654] == direct_issued[0.654]
