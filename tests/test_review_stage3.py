"""Тесты этапа 3: ручная проверка RR, решения по парам и расчёт по меткам."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dataclasses import replace

from vkr.next_eval import sha256_file
from vkr.review import (
    Label,
    evaluate_review,
    load_labels,
    load_proposals,
    write_labels,
    write_proposals,
)
from vkr.review_session import verify_resolution_set
from vkr.structures import Decision, IntervalFeatures, IntervalResult

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _windows() -> dict[str, dict[str, object]]:
    return {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }


def _label(
    peaks: tuple[int, ...] = (50, 130, 210, 290),
    unreadable: tuple[tuple[int, int], ...] = (),
    window_id: str = "W0001",
) -> Label:
    return Label(window_id, "r1", peaks, unreadable, False, "accept")


def _proposal(peaks: tuple[int, ...], decisions: tuple[str, ...]) -> dict[str, object]:
    return {"peaks": peaks, "decisions": decisions}


def test_control_first_rr_only():
    windows = _windows()
    label = _label()
    proposals = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("accept", "reject", "reject"))}
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    assert data["has_decisions"] is True
    assert data["status"] == "ok"
    counts = data["counts"]
    assert counts["proposed"] == 3
    assert counts["accepted"] == 1
    assert counts["review"] == 0
    assert counts["rejected"] == 2
    assert counts["matched"] == 1
    assert counts["reference"] == 3
    assert counts["bad"] == 0
    assert counts["absolute_ms"] == 0.0
    assert (
        counts["accepted"] + counts["review"] + counts["rejected"] == counts["proposed"]
    )
    metrics = data["metrics"]
    assert metrics["coverage"]["numerator"] == 1
    assert metrics["coverage"]["denominator"] == 3
    assert metrics["coverage"]["value"] == pytest.approx(1 / 3)
    assert metrics["wrong"]["numerator"] == 0
    assert metrics["wrong"]["denominator"] == 1
    assert metrics["wrong"]["value"] == 0.0
    assert metrics["mae"]["numerator"] == 0.0
    assert metrics["mae"]["denominator"] == 1
    assert metrics["mae"]["value"] == 0.0
    detector = data["detector"]
    assert detector["counts"]["proposed"] == 3
    assert detector["counts"]["accepted"] == 3
    assert detector["counts"]["matched"] == 3
    assert detector["metrics"]["coverage"]["value"] == 1.0

    legacy = {"W0001": {"m": {"peaks": (50, 130, 210, 290), "accepted": (50, 130)}}}
    legacy_result = evaluate_review({"W0001": label}, windows, proposals=legacy)
    legacy_data = legacy_result["methods"]["m"]
    assert legacy_data["counts"]["accepted"] == 1
    assert legacy_data["counts"]["matched"] == 1
    assert legacy_data["metrics"]["coverage"]["value"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("middle", ["review", "reject"])
def test_control_first_and_third_accepted(middle):
    windows = _windows()
    label = _label()
    proposals = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("accept", middle, "accept"))}
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    counts = data["counts"]
    assert counts["proposed"] == 3
    assert counts["accepted"] == 2
    assert counts["review"] == (1 if middle == "review" else 0)
    assert counts["rejected"] == (1 if middle == "reject" else 0)
    assert counts["matched"] == 2
    assert counts["reference"] == 3
    metrics = data["metrics"]
    assert metrics["coverage"]["numerator"] == 2
    assert metrics["coverage"]["denominator"] == 3
    assert metrics["coverage"]["value"] == pytest.approx(2 / 3)
    assert metrics["mae"]["value"] == 0.0
    assert metrics["wrong"]["numerator"] == 0
    assert metrics["wrong"]["denominator"] == 2
    assert metrics["wrong"]["value"] == 0.0


def test_control_all_rejected():
    windows = _windows()
    label = _label()
    proposals = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("reject", "reject", "reject"))}
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    counts = data["counts"]
    assert counts["proposed"] == 3
    assert counts["accepted"] == 0
    assert counts["rejected"] == 3
    assert counts["matched"] == 0
    assert counts["reference"] == 3
    metrics = data["metrics"]
    assert metrics["coverage"]["numerator"] == 0
    assert metrics["coverage"]["denominator"] == 3
    assert metrics["coverage"]["value"] == 0.0
    assert metrics["coverage"]["status"] == "ok"
    for name in ("mae", "over50", "wrong"):
        assert metrics[name]["value"] is None
        assert metrics[name]["status"] == "нет оценки"
    assert data["detector"]["metrics"]["coverage"]["value"] == 1.0


def test_aggregate_and_roundtrip_proposals_and_labels(tmp_path):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    labels = {
        "W0001": _label(window_id="W0001"),
        "W0002": _label(window_id="W0002"),
    }
    proposals = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("accept", "reject", "reject"))},
        "W0002": {"m": _proposal((50, 130, 210, 290), ("accept", "review", "accept"))},
    }
    result = evaluate_review(labels, windows, proposals=proposals)
    data = result["methods"]["m"]
    counts = data["counts"]
    assert counts["proposed"] == 6
    assert counts["accepted"] == 3
    assert counts["review"] == 1
    assert counts["rejected"] == 2
    assert counts["matched"] == 3
    assert counts["reference"] == 6
    assert data["metrics"]["coverage"]["numerator"] == 3
    assert data["metrics"]["coverage"]["denominator"] == 6
    assert data["metrics"]["coverage"]["value"] == pytest.approx(0.5)
    assert data["metrics"]["mae"]["value"] == 0.0
    assert data["metrics"]["wrong"]["numerator"] == 0
    assert data["metrics"]["wrong"]["denominator"] == 3
    assert data["detector"]["counts"]["accepted"] == 6
    assert data["detector"]["counts"]["matched"] == 6
    assert data["detector"]["metrics"]["coverage"]["value"] == 1.0

    proposals_path = tmp_path / "proposals.csv"
    write_proposals(proposals_path, proposals)
    rows = list(csv.DictReader(proposals_path.open()))
    by_id = {row["window_id"]: row for row in rows}
    assert by_id["W0001"]["accepted"] == "50 130"
    assert by_id["W0001"]["decisions"] == "accept reject reject"
    assert by_id["W0002"]["accepted"] == "50 130 210 290"
    assert by_id["W0002"]["decisions"] == "accept review accept"
    loaded = load_proposals(proposals_path)
    assert loaded["W0001"]["m"]["decisions"] == ("accept", "reject", "reject")
    assert loaded["W0001"]["m"]["accepted"] == (50, 130)
    assert loaded["W0002"]["m"]["decisions"] == ("accept", "review", "accept")
    assert loaded["W0002"]["m"]["accepted"] == (50, 130, 210, 290)
    assert loaded["W0001"]["m"]["has_decisions"] is True
    result2 = evaluate_review(labels, windows, proposals=loaded)
    assert result2["methods"]["m"]["counts"] == counts
    assert result2["methods"]["m"]["metrics"] == data["metrics"]

    labels_path = tmp_path / "labels.csv"
    write_labels(labels_path, labels)
    loaded_labels = load_labels(labels_path, windows)
    result3 = evaluate_review(loaded_labels, windows, proposals=loaded)
    assert result3["methods"]["m"]["counts"] == counts


def test_same_peaks_different_accepted_changes_metrics():
    windows = _windows()
    label = _label()
    all_accept = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("accept", "accept", "accept"))}
    }
    first_only = {
        "W0001": {"m": _proposal((50, 130, 210, 290), ("accept", "reject", "reject"))}
    }
    first = evaluate_review({"W0001": label}, windows, proposals=all_accept)["methods"][
        "m"
    ]
    second = evaluate_review({"W0001": label}, windows, proposals=first_only)[
        "methods"
    ]["m"]
    assert first["detector"]["counts"] == second["detector"]["counts"]
    assert first["detector"]["metrics"] == second["detector"]["metrics"]
    assert first["counts"]["accepted"] == 3
    assert second["counts"]["accepted"] == 1
    assert first["metrics"]["coverage"]["value"] == 1.0
    assert second["metrics"]["coverage"]["value"] == pytest.approx(1 / 3)
    assert first["metrics"]["wrong"]["denominator"] == 3
    assert second["metrics"]["wrong"]["denominator"] == 1


def test_unreadable_pair_excluded_and_no_bridging():
    windows = _windows()
    label = _label(peaks=(100, 200, 300, 400), unreadable=((150, 180),))
    proposals = {
        "W0001": {"m": _proposal((100, 200, 300, 400), ("accept", "accept", "accept"))}
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    counts = data["counts"]
    assert counts["reference"] == 2
    assert counts["proposed"] == 2
    assert counts["accepted"] == 2
    assert counts["matched"] == 2
    assert counts["gaps"] == 1
    assert data["metrics"]["coverage"]["value"] == 1.0

    label2 = _label(peaks=(100, 200, 400), unreadable=((250, 350),))
    proposals2 = {"W0001": {"m": _proposal((100, 200, 400), ("accept", "accept"))}}
    result2 = evaluate_review({"W0001": label2}, windows, proposals=proposals2)
    data2 = result2["methods"]["m"]
    assert data2["counts"]["reference"] == 1
    assert data2["counts"]["proposed"] == 1
    assert data2["counts"]["accepted"] == 1
    assert data2["counts"]["matched"] == 1
    assert data2["counts"]["gaps"] == 1
    assert data2["metrics"]["coverage"]["value"] == 1.0


def test_absent_filter_decisions_not_presented_as_filtered(tmp_path):
    windows = _windows()
    label = _label()
    path = tmp_path / "old_proposals.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["window_id", "method", "peaks", "accepted"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "",
            }
        )
    loaded = load_proposals(path)
    assert loaded["W0001"]["m"]["has_decisions"] is False
    assert loaded["W0001"]["m"]["decisions"] is None
    assert loaded["W0001"]["m"]["accepted"] == ()
    result = evaluate_review({"W0001": label}, windows, proposals=loaded)
    data = result["methods"]["m"]
    assert data["has_decisions"] is False
    assert data["status"] == "нет решений фильтра"
    assert data["counts"] == {}
    assert data["metrics"] == {}
    assert data["filtered"]["has_decisions"] is False
    assert data["detector"]["counts"]["accepted"] == 3
    assert data["detector"]["metrics"]["coverage"]["value"] == 1.0

    path2 = tmp_path / "old_accepted.csv"
    with path2.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["window_id", "method", "peaks", "accepted"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130",
            }
        )
    loaded2 = load_proposals(path2)
    assert loaded2["W0001"]["m"]["has_decisions"] is True
    assert loaded2["W0001"]["m"]["decisions"] == ("accept", "reject", "reject")
    assert loaded2["W0001"]["m"]["accepted"] == (50, 130)
    result2 = evaluate_review({"W0001": label}, windows, proposals=loaded2)
    assert result2["methods"]["m"]["counts"]["accepted"] == 1
    assert result2["methods"]["m"]["metrics"]["coverage"]["value"] == pytest.approx(
        1 / 3
    )

    path3 = tmp_path / "explicit.csv"
    with path3.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["window_id", "method", "peaks", "accepted", "decisions"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130 210 290",
                "decisions": "accept reject reject",
            }
        )
    with pytest.raises(ValueError, match="accepted не совпадает с decisions"):
        load_proposals(path3)

    path4 = tmp_path / "explicit_consistent.csv"
    with path4.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["window_id", "method", "peaks", "accepted", "decisions"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130",
                "decisions": "accept reject reject",
            }
        )
    loaded4 = load_proposals(path4)
    assert loaded4["W0001"]["m"]["decisions"] == ("accept", "reject", "reject")
    assert loaded4["W0001"]["m"]["accepted"] == (50, 130)


def test_load_proposals_validation(tmp_path):
    path = tmp_path / "proposals.csv"
    fields = ["window_id", "method", "peaks", "accepted", "decisions"]

    def write(rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    base = {
        "window_id": "W0001",
        "method": "m",
        "peaks": "50 130 210 290",
        "accepted": "",
        "decisions": "",
    }
    write([base, base])
    with pytest.raises(ValueError, match="повтор"):
        load_proposals(path)
    write([{**base, "peaks": "20 10"}])
    with pytest.raises(ValueError, match="возрастающими"):
        load_proposals(path)
    write([{**base, "peaks": "-1 10"}])
    with pytest.raises(ValueError, match="отрицательными"):
        load_proposals(path)
    write([{**base, "accepted": "50 999"}])
    with pytest.raises(ValueError, match="отсутствует"):
        load_proposals(path)
    write([{**base, "decisions": "accept reject"}])
    with pytest.raises(ValueError, match="число решений"):
        load_proposals(path)
    write([{**base, "decisions": "accept maybe reject"}])
    with pytest.raises(ValueError, match="одним из"):
        load_proposals(path)


def test_roundtrip_empty_proposal(tmp_path):
    path = tmp_path / "proposals.csv"
    proposals = {"W0001": {"m": {"peaks": (), "accepted": ()}}}
    write_proposals(path, proposals)
    loaded = load_proposals(path)
    assert loaded["W0001"]["m"]["has_decisions"] is True
    assert loaded["W0001"]["m"]["decisions"] == ()
    assert loaded["W0001"]["m"]["accepted"] == ()


def test_empty_labels_expected_markup(tmp_path):
    windows = _windows()
    for labels in ({}, None):
        result = evaluate_review(labels, windows)
        assert result["labels_available"] is False
        assert result["status"] == "ожидается разметка"
        assert result["methods"] == {}
    path = tmp_path / "labels_template.csv"
    write_labels(path, {})
    assert load_labels(path, windows, allow_empty=True) == {}


def _make_frozen_run(tmp_path: Path) -> Path:
    config = json.loads((ROOT / "configs/next.json").read_text())
    execution = {
        **config,
        "primary_detector": "neurokit",
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
    }
    execution["rejection_v2"] = {
        **config["rejection_v2"],
        "accept_threshold": 0.6,
    }
    run_dir = tmp_path / "frozen_run"
    run_dir.mkdir()
    frozen_config_path = run_dir / "frozen_config.json"
    frozen_config_path.write_text(json.dumps(execution, ensure_ascii=False, indent=2))
    config_path = ROOT / "configs/next.json"
    protocol_path = ROOT / "docs/experiment-protocol-next.md"
    selected = {"method": "neurokit", "mode": "v2_ecg", "threshold": 0.6}
    frozen_params = {
        "execution_config": "frozen_config.json",
        "execution_sha256": sha256_file(frozen_config_path),
        "config": "configs/next.json",
        "config_sha256": sha256_file(config_path),
        "protocol": "docs/experiment-protocol-next.md",
        "protocol_sha256": sha256_file(protocol_path),
        "selected": selected,
        "selected_threshold": 0.6,
        "selected_mode": "v2_ecg",
        "selected_method": "neurokit",
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "rejection_v2": execution["rejection_v2"],
        "seed": execution["seed"],
        "tolerance_ms": execution["tolerance_ms"],
        "detectors": execution["detectors"],
        "threshold_grid": execution["threshold_grid"],
        "context_s": execution["context_s"],
        "seconds": execution["seconds"],
        "rates": execution["rates"],
        "levels": execution["levels"],
        "sources": execution["sources"],
    }
    (run_dir / "frozen_params.json").write_text(
        json.dumps(frozen_params, ensure_ascii=False, indent=2)
    )
    manifest = {
        "status": "ok",
        "execution_config": "frozen_config.json",
        "execution_sha256": frozen_params["execution_sha256"],
        "frozen_threshold": 0.6,
        "frozen_mode": "v2_ecg",
        "frozen_method": "neurokit",
        "frozen_selected": selected,
        "threshold": 0.6,
        "seed": execution["seed"],
        "detectors": execution["detectors"],
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "config_sha256": frozen_params["config_sha256"],
        "protocol_sha256": frozen_params["protocol_sha256"],
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return run_dir


def _make_ecg(fs: int = 100, n: int = 1000) -> np.ndarray:
    t = np.arange(n)
    y = 0.02 * np.sin(t / fs * 2)
    for p in (50, 130, 210, 290):
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2)
    return y


def _with_reviewer(label: Label, reviewer: str) -> Label:
    return replace(label, reviewer=reviewer)


def _make_resolution_set(
    review_dir: Path,
    windows: dict[str, dict[str, object]],
    resolved_labels: dict[str, Label],
    labels1: dict[str, Label],
    labels2: dict[str, Label],
    *,
    disputed: list[dict[str, object]] | None = None,
    labels1_name: str = "labels_reviewer1.csv",
    labels2_name: str = "labels_reviewer2.csv",
) -> None:
    """Создаёт согласованный комплект: метки рецензентов, labels_resolved.csv,
    discrepancies.json, resolution_status.json и resolution_history.jsonl."""
    disputed = disputed or []
    l1 = review_dir / labels1_name
    l2 = review_dir / labels2_name
    write_labels(l1, labels1)
    write_labels(l2, labels2)
    write_labels(review_dir / "labels_resolved.csv", resolved_labels)
    disputed_ids = sorted({str(d["window_id"]) for d in disputed})
    resolved_ids = sorted(resolved_labels)
    missing = sorted(set(windows) - set(resolved_ids) - set(disputed_ids))
    if disputed_ids:
        status = "есть расхождения"
    elif missing:
        status = "неполное согласование"
    else:
        status = "ok"
    (review_dir / "discrepancies.json").write_text(
        json.dumps(disputed, ensure_ascii=False, indent=2) + "\n"
    )
    status_payload = {
        "status": status,
        "resolved_windows": resolved_ids,
        "disputed_windows": disputed_ids,
        "missing_windows": missing,
        "counts": {
            "total": len(windows),
            "resolved": len(resolved_ids),
            "disputed": len(disputed_ids),
            "missing": len(missing),
        },
        "version": 1,
        "input_sha256": {
            "labels1": sha256_file(l1),
            "labels2": sha256_file(l2),
        },
        "resolved_sha256": sha256_file(review_dir / "labels_resolved.csv"),
    }
    (review_dir / "resolution_status.json").write_text(
        json.dumps(status_payload, ensure_ascii=False, indent=2) + "\n"
    )
    history_lines = [
        json.dumps(
            {
                "timestamp": "2026-12-21T00:00:00+00:00",
                "window_id": wid,
                "event": "agreed",
                "resolved_by": "agreement",
                "note": "метки рецензентов совпали",
                "reasons": [],
                "label": None,
                "labels1": None,
                "labels2": None,
            },
            ensure_ascii=False,
        )
        for wid in resolved_ids
    ]
    (review_dir / "resolution_history.jsonl").write_text(
        "".join(line + "\n" for line in history_lines)
    )


def _make_review_dir(tmp_path: Path, *, with_labels: bool) -> Path:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text("window_id,fs,duration_s\nW0001,100,10.0\n")
    (review_dir / "key.csv").write_text(
        "window_id,patient,record,split,third,category,reason,segment,"
        "segment_offset,start,stop,local_start,local_stop,fs,duration_s\n"
        "W0001,p1,r1,dev,0,clean,,seg1,0,0,1000,0,1000,100,10.0\n"
    )
    ecg = _make_ecg()
    np.savez_compressed(review_dir / "signals.npz", W0001_ecg=ecg, W0001_ppg=ecg)
    if with_labels:
        windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
        peaks = (50, 130, 210, 290)
        labels1 = {"W0001": Label("W0001", "reviewer1", peaks, (), False, "accept")}
        labels2 = {"W0001": Label("W0001", "reviewer2", peaks, (), False, "accept")}
        resolved = {"W0001": Label("W0001", "resolved", peaks, (), False, "accept")}
        _make_resolution_set(review_dir, windows, resolved, labels1, labels2)
    else:
        write_labels(review_dir / "labels_template.csv", {})
    return review_dir


def _make_review_dir_with_labels(
    tmp_path: Path,
    labels: dict[str, Label],
    *,
    window_ids: tuple[str, ...] = ("W0001", "W0002"),
    labels_name: str = "labels_resolved.csv",
    discrepancies: list[dict[str, object]] | None = None,
) -> Path:
    review_dir = tmp_path / "review"
    review_dir.mkdir(parents=True)
    rows = ["window_id,fs,duration_s"]
    key_rows = [
        "window_id,patient,record,split,third,category,reason,segment,"
        "segment_offset,start,stop,local_start,local_stop,fs,duration_s"
    ]
    arrays: dict[str, np.ndarray] = {}
    ecg = _make_ecg()
    for index, wid in enumerate(window_ids):
        rows.append(f"{wid},100,10.0")
        key_rows.append(
            f"{wid},PATIENT_SECRET,RECORD_SECRET,dev,0,clean,,SEGMENT_SECRET,"
            f"0,{index * 1000},{index * 1000 + 1000},0,1000,100,10.0"
        )
        arrays[f"{wid}_ecg"] = ecg
        arrays[f"{wid}_ppg"] = ecg
    (review_dir / "windows.csv").write_text("\n".join(rows) + "\n")
    (review_dir / "key.csv").write_text("\n".join(key_rows) + "\n")
    np.savez_compressed(review_dir / "signals.npz", **arrays)
    if labels_name == "labels_resolved.csv":
        windows = {
            wid: {"fs": 100, "duration_s": 10.0, "n_samples": 1000}
            for wid in window_ids
        }
        labels1 = {
            wid: _with_reviewer(label, "reviewer1") for wid, label in labels.items()
        }
        labels2 = {
            wid: _with_reviewer(label, "reviewer2") for wid, label in labels.items()
        }
        _make_resolution_set(
            review_dir,
            windows,
            labels,
            labels1,
            labels2,
            disputed=discrepancies,
        )
    else:
        write_labels(review_dir / labels_name, labels)
        if discrepancies is not None:
            (review_dir / "discrepancies.json").write_text(
                json.dumps(discrepancies, ensure_ascii=False, indent=2)
            )
    return review_dir


def test_review_evaluate_command_synthetic(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
        command=[
            ".venv/bin/python",
            "scripts/review_evaluate.py",
            "--run-id",
            "test-review",
        ],
    )
    assert result["status"] == "ok"
    assert result["labels_available"] is True
    data = result["methods"]["neurokit"]
    assert data["has_decisions"] is True
    assert data["counts"]["proposed"] == 3
    assert data["counts"]["accepted"] == 3
    assert data["counts"]["matched"] == 3
    assert data["metrics"]["coverage"]["value"] == 1.0
    assert data["detector"]["metrics"]["coverage"]["value"] == 1.0
    assert (out_dir / "review_evaluation.json").exists()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "proposals.csv").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["status"] == "ok"
    assert manifest["seed"] == 20261219
    assert manifest["versions"]["python"]
    assert manifest["input_checksums"]
    assert all(not Path(key).is_absolute() for key in manifest["input_checksums"])
    assert all(
        not Path(path).is_absolute() for path in manifest["paths"].values() if path
    )
    loaded = load_proposals(out_dir / "proposals.csv")
    assert loaded["W0001"]["neurokit"]["decisions"] == (
        "accept",
        "accept",
        "accept",
    )
    assert loaded["W0001"]["neurokit"]["accepted"] == (50, 130, 210, 290)


def test_review_evaluate_command_filtered_subset(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )

    def fake_assess(x, peaks, fs, mode, config, **kwargs):
        labels = ["accept", "reject", "accept"]
        out = []
        for i, (a, b) in enumerate(zip(peaks, peaks[1:])):
            out.append(
                IntervalResult(
                    start=int(a),
                    end=int(b),
                    duration_s=(int(b) - int(a)) / fs,
                    decision=Decision(label=labels[i]),
                    features=IntervalFeatures(
                        start=int(a),
                        end=int(b),
                        duration_s=(int(b) - int(a)) / fs,
                    ),
                )
            )
        return out

    monkeypatch.setattr(script.rejection, "assess_intervals_for_mode", fake_assess)
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
    )
    data = result["methods"]["neurokit"]
    assert data["counts"]["proposed"] == 3
    assert data["counts"]["accepted"] == 2
    assert data["counts"]["rejected"] == 1
    assert data["counts"]["matched"] == 2
    assert data["metrics"]["coverage"]["numerator"] == 2
    assert data["metrics"]["coverage"]["denominator"] == 3
    assert data["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)
    assert data["metrics"]["wrong"]["numerator"] == 0
    assert data["metrics"]["wrong"]["denominator"] == 2
    loaded = load_proposals(out_dir / "proposals.csv")
    assert loaded["W0001"]["neurokit"]["decisions"] == (
        "accept",
        "reject",
        "accept",
    )
    assert loaded["W0001"]["neurokit"]["accepted"] == (50, 130, 210, 290)


def test_review_evaluate_command_no_labels(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=False)
    out_dir = tmp_path / "out"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
    )
    assert result["status"] == "ожидается разметка"
    assert result["labels_available"] is False
    assert result["methods"] == {}
    assert (out_dir / "review_evaluation.json").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["status"] == "ожидается разметка"


def test_review_evaluate_command_disabled_on_tampered_frozen(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    path = frozen_dir / "frozen_config.json"
    config = json.loads(path.read_text())
    config["rejection_v2"]["accept_threshold"] = 0.75
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
    )
    assert result["status"] == "оценка отключена"
    assert result["labels_available"] is False
    assert result["methods"] == {}
    assert result["reason"]
    assert "SHA-256" in result["reason"] or "порог" in result["reason"]
    assert (out_dir / "review_evaluation.json").exists()


def test_review_evaluate_command_disabled_on_missing_frozen(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = tmp_path / "missing"
    frozen_dir.mkdir()
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
    )
    assert result["status"] == "оценка отключена"
    assert result["labels_available"] is False
    assert result["methods"] == {}
    assert "нет файла" in result["reason"]


def test_review_evaluate_cli_relative_command(tmp_path, monkeypatch, capsys):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    code = script.main(
        [
            "--frozen-run-dir",
            str(frozen_dir),
            "--review-dir",
            str(review_dir),
            "--out-dir",
            str(out_dir),
            "--run-id",
            "cli-test",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["commands"]
    for token in manifest["commands"][0]:
        assert not Path(token).is_absolute()


def test_review_evaluate_command_does_not_overwrite_completed(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="test-review",
    )
    with pytest.raises(SystemExit, match="manifest.json"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=out_dir,
            run_id="test-review",
        )


def test_ambiguous_old_accepted_is_not_filter_result(tmp_path):
    windows = _windows()
    label = _label()
    for accepted in ("50 210", "50 130 290"):
        path = tmp_path / f"old_{accepted.replace(' ', '_')}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["window_id", "method", "peaks", "accepted"]
            )
            writer.writeheader()
            writer.writerow(
                {
                    "window_id": "W0001",
                    "method": "m",
                    "peaks": "50 130 210 290",
                    "accepted": accepted,
                }
            )
        loaded = load_proposals(path)
        assert loaded["W0001"]["m"]["has_decisions"] is False
        assert loaded["W0001"]["m"]["decisions"] is None
        assert loaded["W0001"]["m"]["accepted"] == ()
        result = evaluate_review({"W0001": label}, windows, proposals=loaded)
        data = result["methods"]["m"]
        assert data["has_decisions"] is False
        assert data["status"] == "нет решений фильтра"
        assert data["counts"] == {}
        assert data["metrics"] == {}

    proposal = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "accepted": (50, 210),
            }
        }
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposal)
    assert result["methods"]["m"]["has_decisions"] is False
    assert result["methods"]["m"]["status"] == "нет решений фильтра"


def test_accept_reject_accept_roundtrip_with_accepted_pairs(tmp_path):
    windows = _windows()
    label = _label()
    proposals = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "decisions": ("accept", "reject", "accept"),
            }
        }
    }
    path = tmp_path / "proposals.csv"
    write_proposals(path, proposals)
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["accepted"] == "50 130 210 290"
    assert rows[0]["decisions"] == "accept reject accept"
    assert rows[0]["accepted_pairs"] == "50-130;210-290"
    loaded = load_proposals(path)
    assert loaded["W0001"]["m"]["decisions"] == ("accept", "reject", "accept")
    assert loaded["W0001"]["m"]["accepted"] == (50, 130, 210, 290)
    assert loaded["W0001"]["m"]["has_decisions"] is True
    data = evaluate_review({"W0001": label}, windows, proposals=loaded)["methods"]["m"]
    assert data["counts"]["accepted"] == 2
    assert data["counts"]["matched"] == 2
    assert data["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)
    assert data["metrics"]["retained"]["value"] == pytest.approx(2 / 3)

    pairs_only = tmp_path / "pairs_only.csv"
    with pairs_only.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "window_id",
                "method",
                "peaks",
                "accepted",
                "decisions",
                "accepted_pairs",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130 210 290",
                "decisions": "",
                "accepted_pairs": "50-130;210-290",
            }
        )
    loaded_pairs = load_proposals(pairs_only)
    assert loaded_pairs["W0001"]["m"]["decisions"] == (
        "accept",
        "reject",
        "accept",
    )
    assert loaded_pairs["W0001"]["m"]["accepted"] == (50, 130, 210, 290)

    inconsistent = tmp_path / "inconsistent_pairs.csv"
    with inconsistent.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "window_id",
                "method",
                "peaks",
                "accepted",
                "decisions",
                "accepted_pairs",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130 210 290",
                "decisions": "accept reject accept",
                "accepted_pairs": "50-130",
            }
        )
    with pytest.raises(ValueError, match="accepted_pairs не совпадает"):
        load_proposals(inconsistent)


def test_old_accepted_all_peaks_ambiguous_and_explicit_zero(tmp_path):
    windows = _windows()
    label = _label()
    peaks = (50, 130, 210, 290)

    # Старый CSV с accepted="50 130 210 290": возможны accept/reject/accept
    # и accept/accept/accept — пары не восстанавливаем.
    old_all = tmp_path / "old_all.csv"
    with old_all.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["window_id", "method", "peaks", "accepted"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130 210 290",
            }
        )
    loaded = load_proposals(old_all)
    assert loaded["W0001"]["m"]["has_decisions"] is False
    assert loaded["W0001"]["m"]["decisions"] is None
    assert loaded["W0001"]["m"]["accepted"] == ()
    data = evaluate_review({"W0001": label}, windows, proposals=loaded)["methods"]["m"]
    assert data["has_decisions"] is False
    assert data["status"] == "нет решений фильтра"
    assert data["counts"] == {}
    assert data["metrics"] == {}
    assert data["detector"]["counts"]["accepted"] == 3
    assert data["detector"]["metrics"]["coverage"]["value"] == 1.0

    # Явные decisions accept/reject/accept → 2/3.
    explicit = {"W0001": {"m": _proposal(peaks, ("accept", "reject", "accept"))}}
    data_explicit = evaluate_review({"W0001": label}, windows, proposals=explicit)[
        "methods"
    ]["m"]
    assert data_explicit["counts"]["accepted"] == 2
    assert data_explicit["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)

    # Экспорт и повторное чтение сохраняют решения и accepted_pairs.
    path = tmp_path / "proposals.csv"
    write_proposals(path, explicit)
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["decisions"] == "accept reject accept"
    assert rows[0]["accepted_pairs"] == "50-130;210-290"
    loaded_roundtrip = load_proposals(path)
    assert loaded_roundtrip["W0001"]["m"]["decisions"] == (
        "accept",
        "reject",
        "accept",
    )
    assert loaded_roundtrip["W0001"]["m"]["accepted"] == peaks
    assert loaded_roundtrip["W0001"]["m"]["has_decisions"] is True
    data_roundtrip = evaluate_review(
        {"W0001": label}, windows, proposals=loaded_roundtrip
    )["methods"]["m"]
    assert data_roundtrip["counts"]["accepted"] == 2
    assert data_roundtrip["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)

    # accepted_pairs="50-130;210-290" → 2/3.
    pairs_path = tmp_path / "pairs.csv"
    with pairs_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "window_id",
                "method",
                "peaks",
                "accepted",
                "decisions",
                "accepted_pairs",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130 210 290",
                "decisions": "",
                "accepted_pairs": "50-130;210-290",
            }
        )
    loaded_pairs = load_proposals(pairs_path)
    assert loaded_pairs["W0001"]["m"]["decisions"] == (
        "accept",
        "reject",
        "accept",
    )
    data_pairs = evaluate_review({"W0001": label}, windows, proposals=loaded_pairs)[
        "methods"
    ]["m"]
    assert data_pairs["counts"]["accepted"] == 2
    assert data_pairs["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)

    # accepted_pairs="" — явный ноль принятых RR → 0/3.
    zero_path = tmp_path / "zero.csv"
    with zero_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "window_id",
                "method",
                "peaks",
                "accepted",
                "decisions",
                "accepted_pairs",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "",
                "decisions": "",
                "accepted_pairs": "",
            }
        )
    loaded_zero = load_proposals(zero_path)
    assert loaded_zero["W0001"]["m"]["has_decisions"] is True
    assert loaded_zero["W0001"]["m"]["decisions"] == ("reject", "reject", "reject")
    assert loaded_zero["W0001"]["m"]["accepted"] == ()
    data_zero = evaluate_review({"W0001": label}, windows, proposals=loaded_zero)[
        "methods"
    ]["m"]
    assert data_zero["counts"]["accepted"] == 0
    assert data_zero["metrics"]["coverage"]["value"] == 0.0

    # Явные decisions все reject — тоже ноль принятых RR, но с решениями.
    explicit_zero = {"W0001": {"m": _proposal(peaks, ("reject", "reject", "reject"))}}
    data_explicit_zero = evaluate_review(
        {"W0001": label}, windows, proposals=explicit_zero
    )["methods"]["m"]
    assert data_explicit_zero["has_decisions"] is True
    assert data_explicit_zero["counts"]["accepted"] == 0
    assert data_explicit_zero["metrics"]["coverage"]["value"] == 0.0

    # Старый CSV с однозначным accepted="50 130" восстанавливается.
    old_unique = tmp_path / "old_unique.csv"
    with old_unique.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["window_id", "method", "peaks", "accepted"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "window_id": "W0001",
                "method": "m",
                "peaks": "50 130 210 290",
                "accepted": "50 130",
            }
        )
    loaded_unique = load_proposals(old_unique)
    assert loaded_unique["W0001"]["m"]["has_decisions"] is True
    assert loaded_unique["W0001"]["m"]["decisions"] == ("accept", "reject", "reject")
    assert loaded_unique["W0001"]["m"]["accepted"] == (50, 130)
    data_unique = evaluate_review({"W0001": label}, windows, proposals=loaded_unique)[
        "methods"
    ]["m"]
    assert data_unique["counts"]["accepted"] == 1
    assert data_unique["metrics"]["coverage"]["value"] == pytest.approx(1 / 3)


def test_roundtrip_no_decisions_proposal(tmp_path):
    path = tmp_path / "proposals.csv"
    proposals = {
        "W0001": {
            "m": {"peaks": (50, 130, 210, 290), "has_decisions": False},
        }
    }
    write_proposals(path, proposals)
    loaded = load_proposals(path)
    assert loaded["W0001"]["m"]["has_decisions"] is False
    assert loaded["W0001"]["m"]["decisions"] is None
    assert loaded["W0001"]["m"]["accepted"] == ()


def test_review_evaluate_partial_unfinished_and_empty_template(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    label1 = _label(window_id="W0001")
    label2 = _label(window_id="W0002")

    partial_dir = _make_review_dir_with_labels(tmp_path / "partial", {"W0001": label1})
    out = tmp_path / "out_partial"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=partial_dir,
        out_dir=out,
        run_id="partial",
    )
    assert result["status"] == "разметка не завершена"
    assert result["labels_available"] is False
    assert result["windows_labeled"] == 1
    assert result["missing_windows"] == ["W0002"]
    assert result["unfinished_windows"] == []
    assert not (out / "proposals.csv").exists()

    unfinished = Label("W0002", "r1", (50,), (), False, "", status="unfinished")
    unfinished_dir = _make_review_dir_with_labels(
        tmp_path / "unfinished", {"W0001": label1, "W0002": unfinished}
    )
    out2 = tmp_path / "out_unfinished"
    result2 = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=unfinished_dir,
        out_dir=out2,
        run_id="unfinished",
    )
    assert result2["status"] == "разметка не завершена"
    assert result2["unfinished_windows"] == ["W0002"]
    assert result2["missing_windows"] == []
    assert not (out2 / "proposals.csv").exists()

    empty_dir = _make_review_dir_with_labels(
        tmp_path / "empty", {}, labels_name="labels_template.csv"
    )
    out3 = tmp_path / "out_empty"
    result3 = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=empty_dir,
        out_dir=out3,
        run_id="empty",
    )
    assert result3["status"] == "ожидается разметка"
    assert result3["missing_windows"] == ["W0001", "W0002"]
    assert result3["unfinished_windows"] == []

    disputed_dir = _make_review_dir_with_labels(
        tmp_path / "disputed",
        {"W0001": label1, "W0002": label2},
        discrepancies=[{"window_id": "W0002", "reasons": ["peaks"]}],
    )
    out4 = tmp_path / "out_disputed"
    result4 = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=disputed_dir,
        out_dir=out4,
        run_id="disputed",
    )
    assert result4["status"] == "есть расхождения"
    assert result4["disputed_windows"] == ["W0002"]
    assert not (out4 / "proposals.csv").exists()


def test_review_evaluate_no_key_leak_and_effective_threshold(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir_with_labels(
        tmp_path, {"W0001": _label(window_id="W0001")}, window_ids=("W0001",)
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="no-leak",
    )
    assert result["status"] == "ok"
    assert result["params"]["threshold"] == 0.6
    assert result["params"]["effective_threshold"] == 0.6
    assert result["params"]["legacy_threshold"] == 0.65
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["params"]["threshold"] == 0.6
    assert manifest["params"]["effective_threshold"] == 0.6
    assert manifest["params"]["legacy_threshold"] == 0.65
    text = (out_dir / "review_evaluation.json").read_text()
    for token in ("PATIENT_SECRET", "RECORD_SECRET", "SEGMENT_SECRET"):
        assert token not in text
    for method in result["methods"].values():
        for row in method["per_window"]:
            assert "source" not in row
    assert "PATIENT_SECRET" not in (out_dir / "proposals.csv").read_text()


def test_validate_frozen_run_missing_references_and_field_mismatch(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    assert script.validate_frozen_run(frozen_dir)["ok"] is True

    params_path = frozen_dir / "frozen_params.json"
    original = json.loads(params_path.read_text())

    missing_config = {**original, "config": "configs/missing-next.json"}
    params_path.write_text(json.dumps(missing_config, ensure_ascii=False))
    result = script.validate_frozen_run(frozen_dir)
    assert result["ok"] is False
    assert "нет файла configs/missing-next.json" in result["reason"]

    missing_protocol = {**original, "protocol": "docs/missing-protocol.md"}
    params_path.write_text(json.dumps(missing_protocol, ensure_ascii=False))
    result = script.validate_frozen_run(frozen_dir)
    assert result["ok"] is False
    assert "нет файла docs/missing-protocol.md" in result["reason"]

    mismatch = {**original, "threshold_grid": [0.5, 0.6]}
    params_path.write_text(json.dumps(mismatch, ensure_ascii=False))
    result = script.validate_frozen_run(frozen_dir)
    assert result["ok"] is False
    assert "threshold_grid" in result["reason"]

    params_path.write_text(json.dumps(original, ensure_ascii=False))
    review_dir = _make_review_dir_with_labels(
        tmp_path, {"W0001": _label(window_id="W0001")}, window_ids=("W0001",)
    )
    out_dir = tmp_path / "out"
    script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="checksums",
    )
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert "configs/next.json" in manifest["input_checksums"]
    assert "docs/experiment-protocol-next.md" in manifest["input_checksums"]


def test_review_evaluate_overwrite_any_manifest_and_broken(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=False)
    out_dir = tmp_path / "out"
    script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="first",
    )
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["status"] == "ожидается разметка"
    with pytest.raises(SystemExit, match="manifest.json"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=out_dir,
            run_id="second",
        )
    script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="second",
        force=True,
    )

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text("{not json")
    with pytest.raises(SystemExit, match="битый manifest.json"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=broken,
            run_id="broken",
        )


def test_review_evaluate_cli_disabled_nonzero_and_run_id_from_out_dir(
    tmp_path, monkeypatch, capsys
):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "my-run"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    code = script.main(
        [
            "--frozen-run-dir",
            str(frozen_dir),
            "--review-dir",
            str(review_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "my-run"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["run_id"] == "my-run"

    config_path = frozen_dir / "frozen_config.json"
    config = json.loads(config_path.read_text())
    config["rejection_v2"]["accept_threshold"] = 0.75
    config_path.write_text(json.dumps(config, ensure_ascii=False))
    code = script.main(
        [
            "--frozen-run-dir",
            str(frozen_dir),
            "--review-dir",
            str(review_dir),
            "--out-dir",
            str(tmp_path / "disabled"),
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "оценка отключена"


def test_review_evaluate_gap_decisions(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir_with_labels(
        tmp_path, {"W0001": _label(window_id="W0001")}, window_ids=("W0001",)
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )

    def fake_assess(x, peaks, fs, mode, config, **kwargs):
        out = []
        for a, b in ((50, 130), (210, 290)):
            out.append(
                IntervalResult(
                    start=a,
                    end=b,
                    duration_s=(b - a) / fs,
                    decision=Decision(label="accept"),
                    features=IntervalFeatures(start=a, end=b, duration_s=(b - a) / fs),
                )
            )
        return out

    monkeypatch.setattr(script.rejection, "assess_intervals_for_mode", fake_assess)
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="gap",
    )
    data = result["methods"]["neurokit"]
    assert data["counts"]["proposed"] == 2
    assert data["counts"]["accepted"] == 2
    assert data["counts"]["gaps"] == 1
    assert data["counts"]["matched"] == 2
    assert data["metrics"]["coverage"]["value"] == pytest.approx(2 / 3)
    loaded = load_proposals(out_dir / "proposals.csv")
    assert loaded["W0001"]["neurokit"]["decisions"] == (
        "accept",
        "gap",
        "accept",
    )


def test_review_set_cli_validate_empty_and_evaluate_overwrite(tmp_path, capsys):
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text("window_id,fs,duration_s\nW0001,100,10.0\n")
    write_labels(review_dir / "labels_template.csv", {})
    code = script.main(["validate", "--review-dir", str(review_dir)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ожидается разметка"
    assert payload["missing_windows"] == ["W0001"]

    code = script.main(["evaluate", "--review-dir", str(review_dir)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ожидается разметка"
    assert (review_dir / "evaluation.json").exists()
    code = script.main(["evaluate", "--review-dir", str(review_dir)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ошибка"
    code = script.main(["evaluate", "--review-dir", str(review_dir), "--force"])
    assert code == 0
    capsys.readouterr()


def test_review_set_cli_resolve_conflict_and_incomplete(tmp_path, capsys):
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text(
        "window_id,fs,duration_s\nW0001,100,10.0\nW0002,100,10.0\n"
    )
    label1_r1 = Label("W0001", "r1", (50, 130, 210, 290), (), False, "accept")
    label2_r1 = Label("W0002", "r1", (50, 130, 210, 290), (), False, "accept")
    label1_r2 = Label("W0001", "r2", (50, 130, 210, 290), (), False, "accept")
    conflict_r2 = Label("W0002", "r2", (50, 140, 210, 290), (), False, "accept")
    write_labels(
        review_dir / "labels_reviewer1.csv",
        {"W0001": label1_r1, "W0002": label2_r1},
    )
    write_labels(
        review_dir / "labels_reviewer2.csv",
        {"W0001": label1_r2, "W0002": conflict_r2},
    )
    code = script.main(["resolve", "--review-dir", str(review_dir)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "есть расхождения"
    assert payload["disputed_windows"] == ["W0002"]
    assert payload["resolved_windows"] == ["W0001"]
    discrepancies = json.loads((review_dir / "discrepancies.json").read_text())
    assert discrepancies[0]["window_id"] == "W0002"
    status = json.loads((review_dir / "resolution_status.json").read_text())
    assert status["status"] == "есть расхождения"
    assert status["disputed_windows"] == ["W0002"]

    # Изменение входных меток после согласования требует --new-version.
    write_labels(review_dir / "labels_reviewer1.csv", {"W0001": label1_r1})
    write_labels(review_dir / "labels_reviewer2.csv", {"W0001": label1_r2})
    code = script.main(["resolve", "--review-dir", str(review_dir)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ошибка"
    assert "изменились" in payload["error"]

    # Неполное согласование: окно отсутствует у обоих рецензентов.
    code = script.main(["resolve", "--review-dir", str(review_dir), "--new-version"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "неполное согласование"
    assert payload["missing_windows"] == ["W0002"]
    assert payload["disputed_windows"] == []
    # Прежняя версия согласования архивирована.
    assert (review_dir / "labels_resolved.v1.csv").exists()
    assert (review_dir / "resolution_history.v1.jsonl").exists()

    # Оценка не должна молча идти по подмножеству.
    code = script.main(["evaluate", "--review-dir", str(review_dir)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "разметка не завершена"
    assert payload["missing_windows"] == ["W0002"]


def test_review_set_cli_resolve_manual_resolution_and_history(tmp_path, capsys):
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text(
        "window_id,fs,duration_s\nW0001,100,10.0\nW0002,100,10.0\n"
    )
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    label1_r1 = Label("W0001", "r1", (50, 130, 210, 290), (), False, "accept")
    label2_r1 = Label("W0002", "r1", (50, 130, 210, 290), (), False, "accept")
    label1_r2 = Label("W0001", "r2", (50, 130, 210, 290), (), False, "accept")
    conflict_r2 = Label("W0002", "r2", (50, 140, 210, 290), (), False, "accept")
    write_labels(
        review_dir / "labels_reviewer1.csv",
        {"W0001": label1_r1, "W0002": label2_r1},
    )
    write_labels(
        review_dir / "labels_reviewer2.csv",
        {"W0001": label1_r2, "W0002": conflict_r2},
    )
    code = script.main(["resolve", "--review-dir", str(review_dir)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "есть расхождения"
    assert payload["disputed_windows"] == ["W0002"]
    assert payload["resolved_windows"] == ["W0001"]
    assert payload["history"].endswith("resolution_history.jsonl")
    resolved = load_labels(review_dir / "labels_resolved.csv", windows)
    assert set(resolved) == {"W0001"}
    assert resolved["W0001"].reviewer == "resolved"
    history = [
        json.loads(line)
        for line in (review_dir / "resolution_history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [entry["event"] for entry in history] == ["agreed"]
    assert history[0]["labels1"]["reviewer"] == "r1"
    assert history[0]["labels2"]["reviewer"] == "r2"

    resolutions_path = tmp_path / "resolutions.json"
    resolutions_path.write_text(
        json.dumps(
            {
                "W0002": {
                    "peaks": [50, 130, 210, 290],
                    "unreadable": [],
                    "action": "accept",
                    "status": "completed",
                    "notes": "выбрано по ЭКГ",
                    "resolved_by": "Иванов И.И.",
                    "note": "проверено вручную",
                }
            },
            ensure_ascii=False,
        )
    )
    code = script.main(
        [
            "resolve",
            "--review-dir",
            str(review_dir),
            "--resolutions",
            str(resolutions_path),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["disputed_windows"] == []
    assert payload["resolved_windows"] == ["W0001", "W0002"]
    assert payload["missing_windows"] == []
    assert json.loads((review_dir / "discrepancies.json").read_text()) == []
    status = json.loads((review_dir / "resolution_status.json").read_text())
    assert status["status"] == "ok"
    assert status["counts"]["resolved"] == 2
    resolved = load_labels(review_dir / "labels_resolved.csv", windows)
    assert set(resolved) == {"W0001", "W0002"}
    assert resolved["W0002"].peaks == (50, 130, 210, 290)
    assert resolved["W0002"].reviewer == "resolved"
    history = [
        json.loads(line)
        for line in (review_dir / "resolution_history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [entry["event"] for entry in history] == ["agreed", "manual_resolution"]
    manual = history[-1]
    assert manual["window_id"] == "W0002"
    assert manual["resolved_by"] == "Иванов И.И."
    assert manual["note"] == "проверено вручную"
    assert manual["labels1"]["reviewer"] == "r1"
    assert manual["labels2"]["reviewer"] == "r2"


def test_review_evaluate_manifest_paths_neat_outside_root(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="paths",
    )
    assert result["status"] == "ok"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["paths"]["evaluation"] == "review_evaluation.json"
    assert manifest["paths"]["manifest"] == "manifest.json"
    assert manifest["paths"]["proposals"] == "proposals.csv"
    assert result["proposals"] == "proposals.csv"
    assert manifest["paths"]["labels"].startswith("external/")
    for key in manifest["input_checksums"]:
        assert not Path(key).is_absolute()
        assert ".." not in Path(key).parts
    for path in manifest["paths"].values():
        if path:
            assert not Path(path).is_absolute()
            assert ".." not in Path(path).parts
    for key in ("run_dir", "config", "params", "manifest"):
        assert ".." not in Path(manifest["frozen"][key]).parts


def test_review_evaluate_blind_layout(tmp_path, monkeypatch):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = tmp_path / "blind_run"
    (review_dir / "blind").mkdir(parents=True)
    (review_dir / "private").mkdir()
    (review_dir / "reviewers" / "reviewer1").mkdir(parents=True)
    (review_dir / "blind" / "windows.csv").write_text(
        "window_id,fs,duration_s\nW0001,100,10.0\n"
    )
    ecg = _make_ecg()
    np.savez_compressed(review_dir / "blind" / "signals.npz", W0001_ecg=ecg)
    (review_dir / "private" / "key.csv").write_text(
        "window_id,patient,record,split,third,category,reason,segment,"
        "segment_offset,start,stop,local_start,local_stop,fs,duration_s\n"
        "W0001,p1,r1,dev,0,clean,,seg1,0,0,1000,0,1000,100,10.0\n"
    )
    write_labels(review_dir / "reviewers" / "reviewer1" / "labels_template.csv", {})
    out_dir = tmp_path / "out"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out_dir,
        run_id="blind-layout",
    )
    assert result["status"] == "ожидается разметка"
    assert result["windows_total"] == 1
    assert result["missing_windows"] == ["W0001"]

    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    peaks = (50, 130, 210, 290)
    labels1 = {"W0001": Label("W0001", "reviewer1", peaks, (), False, "accept")}
    labels2 = {"W0001": Label("W0001", "reviewer2", peaks, (), False, "accept")}
    resolved = {"W0001": Label("W0001", "resolved", peaks, (), False, "accept")}
    _make_resolution_set(
        review_dir,
        windows,
        resolved,
        labels1,
        labels2,
        labels1_name="reviewers/reviewer1/labels.csv",
        labels2_name="reviewers/reviewer2/labels.csv",
    )
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    out2 = tmp_path / "out2"
    result2 = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out2,
        run_id="blind-layout-ok",
    )
    assert result2["status"] == "ok"
    assert result2["windows"] == 1


# --- 2.2: проверка комплекта согласования перед итоговым расчётом ---


def test_review_evaluate_stale_resolution_set(tmp_path):
    """Входные метки изменились после согласования — ошибка, не расчёт."""
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    path = review_dir / "labels_reviewer1.csv"
    path.write_text(path.read_text().replace("290", "291"))
    with pytest.raises(ValueError, match="устарел"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out",
            run_id="stale",
        )


def test_review_evaluate_all_disputed_status(tmp_path):
    """Все окна спорные — «есть расхождения», а не «ожидается разметка»."""
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    label1 = _label(window_id="W0001")
    label2 = _label(window_id="W0002")
    review_dir = _make_review_dir_with_labels(
        tmp_path,
        {"W0001": label1, "W0002": label2},
        discrepancies=[
            {"window_id": "W0001", "reasons": ["peaks"]},
            {"window_id": "W0002", "reasons": ["peaks"]},
        ],
    )
    out = tmp_path / "out"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out,
        run_id="all-disputed",
    )
    assert result["status"] == "есть расхождения"
    assert result["disputed_windows"] == ["W0001", "W0002"]
    assert result["labels_available"] is False
    assert not (out / "proposals.csv").exists()


def test_review_evaluate_broken_discrepancies_json(tmp_path):
    """Повреждённый discrepancies.json — ошибка, а не «расхождений нет»."""
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    (review_dir / "discrepancies.json").write_text("{broken json")
    with pytest.raises(ValueError, match="повреждён"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out",
            run_id="broken",
        )


def test_review_evaluate_preliminary_labels(tmp_path, monkeypatch):
    """--labels на несогласованный файл: ошибка без --preliminary,
    предварительная оценка с ним."""
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    labels_path = review_dir / "labels_reviewer1.csv"
    monkeypatch.setattr(
        script.detection,
        "detect",
        lambda ecg, fs, method: np.array([50, 130, 210, 290], dtype=int),
    )
    with pytest.raises(ValueError, match="--preliminary"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out1",
            run_id="prelim-err",
            labels_path=labels_path,
        )
    out2 = tmp_path / "out2"
    result = script.run_review_evaluation(
        frozen_run_dir=frozen_dir,
        review_dir=review_dir,
        out_dir=out2,
        run_id="prelim-ok",
        labels_path=labels_path,
        preliminary=True,
    )
    assert result["status"] == "предварительная оценка (не согласовано)"
    assert result["preliminary"] is True
    assert result["labels_available"] is True
    assert (out2 / "review_evaluation.json").exists()
    manifest = json.loads((out2 / "manifest.json").read_text())
    assert manifest["preliminary"] is True


def test_review_set_cli_evaluate_preliminary(tmp_path, capsys):
    """CLI review_set evaluate: --preliminary помечает результат."""
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text("window_id,fs,duration_s\nW0001,100,10.0\n")
    label = Label("W0001", "reviewer1", (50, 130, 210, 290), (), False, "accept")
    write_labels(review_dir / "labels_reviewer1.csv", {"W0001": label})
    proposals_path = review_dir / "proposals.csv"
    write_proposals(
        proposals_path,
        {
            "W0001": {
                "m": {
                    "peaks": (50, 130, 210, 290),
                    "decisions": ("accept", "accept", "accept"),
                }
            }
        },
    )
    base = [
        "evaluate",
        "--review-dir",
        str(review_dir),
        "--labels",
        str(review_dir / "labels_reviewer1.csv"),
        "--proposals",
        str(proposals_path),
        "--out",
        str(tmp_path / "evaluation.json"),
    ]
    code = script.main(base)
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ошибка"
    assert "--preliminary" in payload["error"]

    code = script.main(base + ["--preliminary"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "предварительная оценка (не согласовано)"
    assert payload["preliminary"] is True
    saved = json.loads((tmp_path / "evaluation.json").read_text())
    assert saved["preliminary"] is True


# --- регрессии ревью ядра: CLI и проверка комплекта ---


def test_review_set_cli_resolve_repeated_with_resolutions_idempotent(tmp_path, capsys):
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text(
        "window_id,fs,duration_s\nW0001,100,10.0\nW0002,100,10.0\n"
    )
    label1_r1 = Label("W0001", "r1", (50, 130, 210, 290), (), False, "accept")
    label2_r1 = Label("W0002", "r1", (50, 130, 210, 290), (), False, "accept")
    label1_r2 = Label("W0001", "r2", (50, 130, 210, 290), (), False, "accept")
    conflict_r2 = Label("W0002", "r2", (50, 140, 210, 290), (), False, "accept")
    write_labels(
        review_dir / "labels_reviewer1.csv",
        {"W0001": label1_r1, "W0002": label2_r1},
    )
    write_labels(
        review_dir / "labels_reviewer2.csv",
        {"W0001": label1_r2, "W0002": conflict_r2},
    )
    assert script.main(["resolve", "--review-dir", str(review_dir)]) == 0
    capsys.readouterr()
    resolutions_path = tmp_path / "resolutions.json"
    resolutions_path.write_text(
        json.dumps(
            {
                "W0002": {
                    "peaks": [50, 130, 210, 290],
                    "unreadable": [],
                    "action": "accept",
                    "status": "completed",
                    "notes": "выбрано",
                    "resolved_by": "Иванов И.И.",
                    "note": "проверено",
                }
            },
            ensure_ascii=False,
        )
    )
    args = [
        "resolve",
        "--review-dir",
        str(review_dir),
        "--resolutions",
        str(resolutions_path),
    ]
    assert script.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["disputed_windows"] == []
    history_path = review_dir / "resolution_history.jsonl"
    history_before = history_path.read_text()
    resolved_before = (review_dir / "labels_resolved.csv").read_text()
    assert script.main(args) == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["status"] == "ok"
    assert payload2["disputed_windows"] == []
    assert history_path.read_text() == history_before
    assert (review_dir / "labels_resolved.csv").read_text() == resolved_before
    history = [json.loads(line) for line in history_before.splitlines() if line.strip()]
    assert [entry["event"] for entry in history] == ["agreed", "manual_resolution"]

    unknown_path = tmp_path / "unknown.json"
    unknown_path.write_text(
        json.dumps(
            {
                "W9999": {
                    "peaks": [50],
                    "action": "accept",
                    "status": "completed",
                    "resolved_by": "Иванов",
                }
            },
            ensure_ascii=False,
        )
    )
    assert (
        script.main(
            [
                "resolve",
                "--review-dir",
                str(review_dir),
                "--resolutions",
                str(unknown_path),
            ]
        )
        == 1
    )
    payload3 = json.loads(capsys.readouterr().out)
    assert payload3["status"] == "ошибка"
    assert "не входят в расхождения" in payload3["error"]


def test_review_set_cli_evaluate_missing_labels_file(tmp_path, capsys):
    script = _load_script("review_set.py")
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    (review_dir / "windows.csv").write_text("window_id,fs,duration_s\nW0001,100,10.0\n")
    missing = tmp_path / "missing.csv"
    code = script.main(
        [
            "evaluate",
            "--review-dir",
            str(review_dir),
            "--labels",
            str(missing),
            "--out",
            str(tmp_path / "evaluation.json"),
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ошибка"
    assert "нет файла меток" in payload["error"]


@pytest.mark.parametrize("field", ["disputed_windows", "resolved_windows"])
def test_verify_resolution_set_rejects_null_window_lists(tmp_path, capsys, field):
    script = _load_script("review_set.py")
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    status_path = review_dir / "resolution_status.json"
    status = json.loads(status_path.read_text())
    status[field] = None
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    code = script.main(
        [
            "evaluate",
            "--review-dir",
            str(review_dir),
            "--out",
            str(tmp_path / "evaluation.json"),
        ]
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ошибка"
    assert field in payload["error"]
    assert "списком строк" in payload["error"]


def test_verify_resolution_set_requires_inputs_and_hashes(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    status_path = review_dir / "resolution_status.json"
    original_status = status_path.read_text()
    status = json.loads(original_status)

    broken = dict(status)
    broken.pop("input_sha256")
    status_path.write_text(json.dumps(broken, ensure_ascii=False, indent=2))
    with pytest.raises(ValueError, match="нет input_sha256"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out_no_input",
            run_id="no-input",
        )

    broken = dict(status)
    broken["input_sha256"] = {
        "labels1": status["input_sha256"]["labels1"],
        "labels2": status["input_sha256"]["labels1"],
    }
    status_path.write_text(json.dumps(broken, ensure_ascii=False, indent=2))
    with pytest.raises(ValueError, match="совпадают"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out_same_hash",
            run_id="same-hash",
        )

    status_path.write_text(original_status)
    (review_dir / "labels_reviewer1.csv").unlink()
    with pytest.raises(ValueError, match="нет файла входных меток labels1"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out_missing_labels",
            run_id="missing-labels",
        )


def test_verify_resolution_set_rejects_same_or_missing_input_paths(tmp_path):
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    kwargs = {
        "resolved_path": review_dir / "labels_resolved.csv",
        "discrepancies_path": review_dir / "discrepancies.json",
        "status_path": review_dir / "resolution_status.json",
        "history_path": review_dir / "resolution_history.jsonl",
        "labels1_path": review_dir / "labels_reviewer1.csv",
        "labels2_path": review_dir / "labels_reviewer2.csv",
    }
    with pytest.raises(ValueError, match="разными файлами"):
        verify_resolution_set(
            **{**kwargs, "labels2_path": review_dir / "labels_reviewer1.csv"}
        )
    with pytest.raises(ValueError, match="не передан путь"):
        verify_resolution_set(**{**kwargs, "labels1_path": None})


def test_review_evaluate_rejects_tampered_resolved_labels(tmp_path):
    script = _load_script("review_evaluate.py")
    frozen_dir = _make_frozen_run(tmp_path)
    review_dir = _make_review_dir(tmp_path, with_labels=True)
    resolved_path = review_dir / "labels_resolved.csv"
    resolved_path.write_text(resolved_path.read_text().replace("290", "291"))
    with pytest.raises(ValueError, match="labels_resolved.csv изменён"):
        script.run_review_evaluation(
            frozen_run_dir=frozen_dir,
            review_dir=review_dir,
            out_dir=tmp_path / "out",
            run_id="tampered-resolved",
        )
