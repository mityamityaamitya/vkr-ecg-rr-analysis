import json
from pathlib import Path

import numpy as np
import pytest

from vkr.config import config_hash, load_config, validate_config


def test_config_load_and_hash():
    c = load_config("configs/base.json")
    assert c["seed"] == 20261219
    assert config_hash(c) == config_hash(
        json.loads(Path("configs/base.json").read_text())
    )
    with pytest.raises(ValueError, match="threshold"):
        validate_config(dict(c, threshold=1.5))
    with pytest.raises(ValueError, match="bands"):
        validate_config(dict(c, bands=[[0.5, 35], [0.4, 100]]))
    bad = dict(c)
    bad.pop("seed")
    with pytest.raises(ValueError, match="seed"):
        validate_config(bad)


def test_signal_processing_shared():
    from vkr import signal_processing, visualization

    assert visualization.filtered is signal_processing.filtered
    assert visualization.envelope is signal_processing.envelope
    x = np.sin(np.arange(1000) / 100 * 2 * np.pi * 5)
    y = signal_processing.filtered(x, 100, [0.5, 35])
    assert y.shape == x.shape and np.isfinite(y).all()
    assert signal_processing.envelope(np.arange(10)).tolist() == list(range(10))


def test_structures():
    from vkr.structures import (
        Decision,
        IntervalFeatures,
        IntervalResult,
        Metrics,
        Peak,
    )

    peak = Peak(sample=10, method="xqrs")
    features = IntervalFeatures(start=10, end=110, duration_s=1.0)
    decision = Decision(label="review", reasons=("near_double_rr",), score=0.5)
    result = IntervalResult(
        start=10, end=110, duration_s=1.0, decision=decision, features=features
    )
    metric = Metrics(name="coverage", numerator=1, denominator=2, value=0.5)
    assert peak.sample == 10
    assert result.decision.label == "review"
    assert metric.value == 0.5


def test_paths_isolation(tmp_path):
    from vkr import data, visualization

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        run1 = tmp_path / "run1"
        run2 = tmp_path / "run2"
        data.set_paths(run1)
        data.T.mkdir(parents=True)
        data.F.mkdir(parents=True)
        data.table("a.csv", [{"x": 1}])
        visualization.plot(
            Path("p.png"),
            "t",
            np.zeros((100, 1)),
            100,
            0,
            ["ЭКГ"],
            [[0.5, 35]],
        )
        data.set_paths(run2)
        data.T.mkdir(parents=True)
        data.F.mkdir(parents=True)
        data.table("b.csv", [{"x": 2}])
        visualization.plot(
            Path("q.png"),
            "t",
            np.zeros((100, 1)),
            100,
            0,
            ["ЭКГ"],
            [[0.5, 35]],
        )
        assert (run1 / "tables/a.csv").exists()
        assert not (run1 / "tables/b.csv").exists()
        assert (run2 / "tables/b.csv").exists()
        assert not (run2 / "tables/a.csv").exists()
        assert (run1 / "figures/p.png").exists()
        assert not (run1 / "figures/q.png").exists()
        assert (run2 / "figures/q.png").exists()
        assert not (run2 / "figures/p.png").exists()
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_cli_manifest_and_isolation(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import data

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)

    def fake_catalog(channels):
        data.table("segments.csv", [{"segment": "s"}])
        return ([{"record": "r"}], [{"segment": "s"}])

    monkeypatch.setattr(cli, "catalog", fake_catalog)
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
        run1 = tmp_path / "run1"
        run2 = tmp_path / "run2"
        cli.main(["check", "--results-dir", str(run1), "--run-id", "r1"])
        cli.main(["check", "--results-dir", str(run2), "--run-id", "r2"])
        m1 = json.loads((run1 / "manifest.json").read_text())
        m2 = json.loads((run2 / "manifest.json").read_text())
        assert m1["run_id"] == "r1" and m2["run_id"] == "r2"
        assert m1["action"] == "check" and m1["status"] == "ok"
        assert m1["config_sha256"] == config_hash(load_config("configs/base.json"))
        assert {
            "run_id",
            "action",
            "mode",
            "config",
            "config_sha256",
            "git_head",
            "versions",
            "seed",
            "data_volume",
            "checks",
            "status",
            "started_at",
            "finished_at",
        } <= m1.keys()
        assert (run1 / "tables/segments.csv").exists()
        assert (run2 / "tables/segments.csv").exists()
        assert not (run1 / "tables/segments.csv").samefile(run2 / "tables/segments.csv")
        assert not (run1 / "manifest.json").samefile(run2 / "manifest.json")
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_cli_pilot_stage_dirs(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import data, experiment, report

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    calls = {}

    def fake_run(c, pilot, workers, rejection_mode="legacy"):
        calls["run"] = (pilot, workers, rejection_mode)
        data.table("pilot_summary.csv", [{"windows": 1}])
        return {"records": 1, "segments": 1, "windows": 1}

    def fake_report(mode):
        calls["report"] = mode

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
        cli.main(["pilot", "--results-dir", str(root), "--run-id", "r1"])
        assert calls["run"] == (True, 5, "v2_ecg")
        assert calls["report"] == "pilot"
        assert (root / "candidate/tables/pilot_summary.csv").exists()
        assert (root / "manifest.json").exists()
        assert not (root / "baseline").exists()
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["run_id"] == "r1"
        assert manifest["action"] == "pilot"
        assert manifest["rejection_mode"] == "v2_ecg"
        assert manifest["threshold"] == 0.65
        assert manifest["ppg_mode"] == "off"
        assert manifest["version"] == "v2"
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_manifest_not_written_on_failure(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import data

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)

    def fail(channels):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "catalog", fail)
    try:
        run = tmp_path / "run"
        with pytest.raises(RuntimeError, match="boom"):
            cli.main(["check", "--results-dir", str(run), "--run-id", "r"])
        assert not (run / "manifest.json").exists()
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_rejection_mode_dispatch():
    from vkr.detection import artificial
    from vkr.rejection import assess_mode
    from vkr.structures import IntervalResult

    x, peaks = artificial(125, 30)
    sc, reasons = assess_mode(x, peaks, 125, False, "legacy")
    assert len(sc) == len(peaks) and len(reasons) == len(peaks)
    results = assess_mode(x, peaks, 125, False, "v2")
    assert len(results) == len(peaks) - 1
    assert all(isinstance(r, IntervalResult) and r.version == "v2" for r in results)


def test_v2_mode_stage_dirs(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import data, experiment, report

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    calls = {}

    def fake_run(c, pilot, workers, rejection_mode="legacy"):
        calls["run"] = (pilot, workers, rejection_mode)
        data.table("pilot_summary.csv", [{"windows": 1}])
        return {"records": 1, "segments": 1, "windows": 1}

    def fake_report(mode):
        calls["report"] = mode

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
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
                "--rejection-mode",
                "v2",
            ]
        )
        assert calls["run"] == (True, 5, "v2_auto")
        assert calls["report"] == "pilot"
        assert (root / "candidate/tables/pilot_summary.csv").exists()
        assert not (root / "baseline").exists()
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["rejection_mode"] == "v2_auto"
        assert manifest["requested_rejection_mode"] == "v2"
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old
