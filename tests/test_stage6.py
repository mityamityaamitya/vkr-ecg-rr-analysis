"""Интеграционные проверки этапа 6: детекторы, манифесты, поток и метрики."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from vkr import data, experiment
from vkr.config import load_config


def test_detection_explicit_methods_and_missing_dependency(monkeypatch):
    from vkr import detection

    x, _ = detection.artificial(100, 30)
    assert detection.METHODS == ["xqrs", "neurokit"]

    monkeypatch.setattr(detection, "wfdb", None)
    with pytest.raises(ImportError, match="wfdb"):
        detection.detect(x[:, 0], 100, "xqrs")
    # Альтернатива запускается только по явному имени.
    assert len(detection.detect(x[:, 0], 100, "energy")) > 0

    monkeypatch.setattr(detection, "nk", None)
    with pytest.raises(ImportError, match="neurokit2"):
        detection.detect(x[:, 0], 100, "neurokit")
    with pytest.raises(ImportError, match="neurokit2"):
        detection.nk_quality(x, 100)
    with pytest.raises(ValueError):
        detection.detect(x[:, 0], 100, "unknown")


def test_manifest_per_stage_and_isolation(tmp_path, monkeypatch):
    from vkr import __main__ as cli
    from vkr import report

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    calls: list[tuple] = []

    def fake_run(c, pilot, workers, rejection_mode="legacy"):
        calls.append((pilot, workers, rejection_mode))
        data.table("pilot_summary.csv", [{"windows": 1, "mode": rejection_mode}])
        return {"records": 1, "segments": 1, "windows": 1}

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
                "--results-dir",
                str(root),
                "--run-id",
                "r1",
                "--rejection-mode",
                "legacy",
            ]
        )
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
        baseline = json.loads((root / "baseline/manifest.json").read_text())
        candidate = json.loads((root / "candidate/manifest.json").read_text())
        summary = json.loads((root / "manifest.json").read_text())
        assert baseline["stage"] == "baseline"
        assert baseline["rejection_mode"] == "legacy"
        assert candidate["stage"] == "candidate"
        assert candidate["rejection_mode"] == "v2_auto"
        assert candidate["requested_rejection_mode"] == "v2"
        assert set(summary["stages"]) == {"baseline", "candidate"}
        assert summary["last_stage"] == "candidate"
        assert summary["stages"]["baseline"]["manifest"].endswith(
            "baseline/manifest.json"
        )
        assert summary["stages"]["candidate"]["manifest"].endswith(
            "candidate/manifest.json"
        )
        b = root / "baseline/tables/pilot_summary.csv"
        c = root / "candidate/tables/pilot_summary.csv"
        assert b.exists() and c.exists()
        assert not b.samefile(c)
        assert "legacy" in b.read_text()
        assert "v2" in c.read_text()
        assert calls.count((True, 5, "legacy")) == 1
        assert calls.count((True, 5, "v2_auto")) == 1
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_manifest_not_written_on_stage_failure(tmp_path, monkeypatch):
    from vkr import __main__ as cli

    old = (data.RESULTS, data.T, data.F, data.SIGNALS)

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(experiment, "run", fail)
    try:
        root = tmp_path / "run"
        with pytest.raises(RuntimeError, match="boom"):
            cli.main(["pilot", "--results-dir", str(root), "--run-id", "r1"])
        assert not (root / "baseline/manifest.json").exists()
        assert not (root / "manifest.json").exists()
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


@pytest.mark.parametrize("fs", [100, 125])
def test_streaming_blocks_short_nan_flat(tmp_path, monkeypatch, fs):
    c = load_config("configs/v2.json")
    x, truth = experiment.artificial(fs, 30)
    x = x.copy()
    p = int(truth[10])
    x[p + 5 : p + 15, 0] = np.nan
    x[int(truth[20]) : int(truth[20]) + fs, 0] = 0.5

    monkeypatch.setattr(experiment, "METHODS", ["energy"])
    monkeypatch.setattr(experiment, "read", lambda path, a, b, names: x[a:b])
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        data.set_paths(tmp_path)
        folder = data.T / "batch"
        folder.mkdir(parents=True)
        s = dict(
            segment="s",
            record="r",
            patient="model",
            path=Path("dummy"),
            fs=fs,
            n=len(x),
            offset=0,
        )
        rows = experiment.blocks((s, c, folder, "v2"))
        assert rows
        with gzip.open(folder / "dummy.csv.gz", "rt") as stream:
            records = list(csv.DictReader(stream))
        assert records
        assert {r["decision"] for r in records} <= {
            "accept",
            "reject",
            "review",
            "start_or_gap",
        }
        assert any(r["decision"] == "start_or_gap" for r in records)
        flat_rejected = [
            r
            for r in records
            if r["decision"] == "reject"
            and any(
                reason in r["reasons"]
                for reason in ("flat", "near_constant", "low_variability")
            )
        ]
        assert flat_rejected
        # RR согласован с соседними пиками внутри потока.
        prev: dict[str, int] = {}
        for r in records:
            sample = int(r["sample"])
            if r["rr_ms"]:
                assert sample > prev[r["method"]]
                assert float(r["rr_ms"]) == pytest.approx(
                    1000 * (sample - prev[r["method"]]) / fs
                )
            prev[r["method"]] = sample

        # Короткий блок: меньше двух секунд, строк RR нет.
        short = dict(s, n=fs)
        assert experiment.blocks((short, c, folder, "v2")) == []
        with gzip.open(folder / "dummy.csv.gz", "rt") as stream:
            assert list(csv.DictReader(stream)) == []

        # Полностью плоский сигнал: пиков нет, строк RR нет.
        flat = np.full((fs * 30, 1), 0.5)
        monkeypatch.setattr(experiment, "read", lambda path, a, b, names: flat[a:b])
        assert experiment.blocks((s, c, folder, "v2"))
        with gzip.open(folder / "dummy.csv.gz", "rt") as stream:
            assert list(csv.DictReader(stream)) == []
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_run_same_seed_different_workers(tmp_path, monkeypatch):
    c = load_config("configs/v2.json")
    x, _ = experiment.artificial(100, 30)
    code = tmp_path / "code"
    code.mkdir()
    (tmp_path / "data/apnea-ecg").mkdir(parents=True)
    (tmp_path / "data/apnea-ecg/RECORDS").write_text("")
    monkeypatch.chdir(code)
    monkeypatch.setattr(experiment, "METHODS", ["energy"])
    monkeypatch.setattr(experiment, "read", lambda path, a, b, names: x[a:b])
    monkeypatch.setattr(experiment, "compare", lambda *args, **kwargs: None)

    def fake_catalog(channels):
        segment = dict(
            segment="s1",
            record="r1",
            patient="model",
            path=Path("dummy"),
            fs=100,
            n=len(x),
            offset=0,
            status="ok",
            valid=len(x),
        )
        return ([{"record": "r1", "eligible": True}], [segment])

    monkeypatch.setattr(experiment, "catalog", fake_catalog)

    class FakeExecutor:
        def __init__(self, workers):
            self.workers = workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, iterable, chunksize=1):
            return [fn(item) for item in iterable]

    monkeypatch.setattr(experiment, "ProcessPoolExecutor", FakeExecutor)
    old = (data.RESULTS, data.T, data.F, data.SIGNALS)
    try:
        outputs = []
        for workers in (1, 2):
            root = tmp_path / f"run{workers}"
            data.set_paths(root)
            data.T.mkdir(parents=True)
            data.F.mkdir(parents=True)
            summary = experiment.run(c, False, workers, rejection_mode="v2")
            outputs.append((root, summary))
        assert outputs[0][1] == outputs[1][1]
        assert (outputs[0][0] / "tables/batch_summary.csv").read_text() == (
            outputs[1][0] / "tables/batch_summary.csv"
        ).read_text()
        assert (outputs[0][0] / "tables/batch.json").read_text() == (
            outputs[1][0] / "tables/batch.json"
        ).read_text()
        with gzip.open(outputs[0][0] / "tables/batch/dummy.csv.gz", "rt") as f1:
            first = f1.read()
        with gzip.open(outputs[1][0] / "tables/batch/dummy.csv.gz", "rt") as f2:
            second = f2.read()
        assert first == second
    finally:
        data.RESULTS, data.T, data.F, data.SIGNALS = old


def test_zero_coverage_no_estimate():
    from vkr.evaluation_v2 import format_metric, metrics_from_counts

    metrics = metrics_from_counts(
        {
            "matched": 0,
            "reference": 10,
            "issued": 0,
            "proposed": 5,
            "complete": True,
        }
    )
    assert metrics["coverage"]["value"] == 0.0
    assert metrics["mae"]["value"] is None
    assert metrics["mae"]["status"] == "нет оценки"
    assert metrics["over50"]["value"] is None
    assert format_metric(metrics["mae"]) == "нет оценки"
    empty = metrics_from_counts({})
    assert empty["se"]["value"] is None
    assert empty["se"]["status"] == "нет оценки"


@pytest.mark.skipif(
    not Path("results/v2/20261219-v2/baseline/tables/batch_summary.csv").exists(),
    reason="нет финальных прогонов v2",
)
def test_final_results_consistency():
    root = Path("results/v2/20261219-v2")
    for stage in ("baseline", "candidate"):
        manifest = json.loads((root / stage / "manifest.json").read_text())
        assert manifest["status"] == "ok"
        assert manifest["stage"] == stage
        groups: dict[str, str] = {}
        with (root / stage / "tables/batch_summary.csv").open() as stream:
            for row in csv.DictReader(stream):
                assert groups.setdefault(row["group"], row["split"]) == row["split"]
    summary = json.loads((root / "manifest.json").read_text())
    assert set(summary["stages"]) == {"baseline", "candidate"}
    for mode in ("pilot", "batch"):
        with (root / "candidate/tables" / f"{mode}_overall.csv").open() as stream:
            for row in csv.DictReader(stream):
                if float(row["cut"]) != 0.65:
                    continue
                proposed = float(row["proposed"])
                review = float(row["review"])
                if proposed:
                    assert float(row["review_share"]) == pytest.approx(
                        review / proposed
                    )
