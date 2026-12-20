import csv
import json
from pathlib import Path

import numpy as np
import pytest

from vkr.review import (
    ANON_COLUMNS,
    LABEL_COLUMNS,
    Label,
    anonymize,
    build_review_set,
    evaluate_review,
    load_labels,
    parse_peaks,
    parse_unreadable,
    resolve_discrepancies,
    select_windows,
)


def _windows_rows():
    rows = []
    for split in ("dev", "test"):
        for category in ("clean", "noisy"):
            for third in range(3):
                for record_idx in range(2):
                    for item in range(2):
                        rows.append(
                            {
                                "patient": f"p{split}",
                                "record": f"{split}-rec{record_idx}",
                                "split": split,
                                "third": third,
                                "category": category,
                                "reason": "",
                                "segment": f"seg{record_idx}",
                                "segment_offset": 1000,
                                "start": 1000 + third * 100 + item * 10,
                                "stop": 1000 + third * 100 + item * 10 + 50,
                                "fs": 100,
                                "duration_s": 0.5,
                                "ecg_category": category,
                                "ecg_reason": "",
                                "ecg_missing": 0.0,
                                "ecg_flat": 0.0,
                                "ecg_rail": 0.0,
                                "ecg_span": 1.0,
                                "ecg_drift": 0.0,
                                "ecg_high": 0.0,
                                "ecg_similarity": 0.9,
                                "ecg_ambiguous": False,
                                "ppg_category": category,
                                "ppg_reason": "",
                                "ppg_missing": 0.0,
                                "ppg_flat": 0.0,
                                "ppg_rail": 0.0,
                                "ppg_span": 1.0,
                                "ppg_drift": 0.0,
                                "ppg_high": 0.0,
                                "ppg_similarity": 0.9,
                                "ppg_ambiguous": False,
                            }
                        )
    return rows


def _write_windows_csv(path: Path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_anonymization_and_build(tmp_path):
    rows = _windows_rows()
    windows_csv = tmp_path / "windows.csv"
    _write_windows_csv(windows_csv, rows)
    out = tmp_path / "review"
    docs = tmp_path / "docs" / "summary.json"

    def reader(key_row, segments):
        n = int(round(key_row["duration_s"] * key_row["fs"]))
        return np.zeros(n), np.ones(n)

    summary = build_review_set(
        windows_csv,
        out,
        seed=7,
        per_stratum=1,
        docs_summary=docs,
        signal_reader=reader,
    )
    assert summary["n_windows"] == 12
    assert summary["labels_available"] is False
    assert summary["status"] == "ожидает ручной разметки"
    anon = list(csv.DictReader((out / "windows.csv").open()))
    key = list(csv.DictReader((out / "key.csv").open()))
    assert len(anon) == len(key) == 12
    assert [r["window_id"] for r in anon] == [f"W{i:04d}" for i in range(1, 13)]
    forbidden = {
        "patient",
        "record",
        "segment",
        "segment_offset",
        "start",
        "stop",
        "absolute_start",
        "absolute_stop",
        "third",
    }
    assert forbidden.isdisjoint(anon[0].keys())
    assert set(anon[0]) == set(ANON_COLUMNS)
    assert {r["window_id"] for r in anon} == {r["window_id"] for r in key}
    assert all(r["patient"] and r["record"] for r in key)
    template = list(csv.DictReader((out / "labels_template.csv").open()))
    assert list(template[0]) == LABEL_COLUMNS
    assert all(r["peaks"] == "" and r["action"] == "" for r in template)
    header = (out / "labels_template.csv").read_text().splitlines()[0]
    for hidden in ("xqrs", "neurokit", "legacy", "v2"):
        assert hidden not in header.lower()
    assert (out / "signals.npz").exists()
    assert (out / "labels_reviewer2_template.csv").exists()
    compact = json.loads(docs.read_text())
    text = docs.read_text()
    assert "pdev" not in text and "pest" not in text
    assert "dev-rec" not in text and "test-rec" not in text
    assert compact["labels_available"] is False
    assert compact["n_windows"] == 12


def test_selection_determinism_and_stratification():
    rows = _windows_rows()
    first = select_windows(rows, seed=11, per_stratum=2)
    second = select_windows(rows, seed=11, per_stratum=2)
    other = select_windows(rows, seed=12, per_stratum=2)
    assert [r["record"] + str(r["start"]) for r in first] == [
        r["record"] + str(r["start"]) for r in second
    ]
    assert [r["record"] + str(r["start"]) for r in first] != [
        r["record"] + str(r["start"]) for r in other
    ]
    assert len(first) == 24
    counts = {}
    for row in first:
        key = (row["split"], row["category"], row["third"])
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 12
    assert set(counts.values()) == {2}
    # Внутри страты окна берутся из разных записей.
    for key in counts:
        records = {
            row["record"]
            for row in first
            if (row["split"], row["category"], row["third"]) == key
        }
        assert len(records) == 2


def test_anonymize_key_coordinates():
    rows = _windows_rows()[:1]
    anon, key = anonymize(rows)
    assert anon[0]["window_id"] == "W0001"
    assert key[0]["local_start"] == key[0]["start"] - key[0]["segment_offset"]
    assert key[0]["local_stop"] == key[0]["stop"] - key[0]["segment_offset"]


def _write_labels(path: Path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _label_row(window_id="W0001", **kwargs):
    row = {
        "window_id": window_id,
        "reviewer": "r1",
        "peaks": "10 20 30",
        "unreadable_start": "",
        "unreadable_end": "",
        "corrected": "false",
        "action": "accept",
        "notes": "",
    }
    row.update(kwargs)
    return row


def test_parse_peaks_and_unreadable():
    assert parse_peaks("10 20 30") == (10, 20, 30)
    assert parse_peaks("") == ()
    with pytest.raises(ValueError, match="возрастающими"):
        parse_peaks("20 10")
    with pytest.raises(ValueError, match="дубликат"):
        parse_peaks("10 10")
    with pytest.raises(ValueError, match="целыми"):
        parse_peaks("10 x")
    assert parse_unreadable("10;50", "20;60") == ((10, 20), (50, 60))
    with pytest.raises(ValueError, match="совпадает"):
        parse_unreadable("10", "20;30")
    with pytest.raises(ValueError, match="пересекаются"):
        parse_unreadable("10;15", "20;30")
    with pytest.raises(ValueError, match="некорректный"):
        parse_unreadable("20", "10")


def test_load_labels_validation(tmp_path):
    windows = {"W0001": {"fs": 100, "duration_s": 1.0, "n_samples": 100}}
    path = tmp_path / "labels.csv"
    _write_labels(path, [_label_row()])
    labels = load_labels(path, windows)
    assert labels["W0001"].peaks == (10, 20, 30)

    cases = [
        ([_label_row(), _label_row()], "повтор window_id"),
        ([_label_row(peaks="10 20 100")], "вне окна"),
        (
            [_label_row(peaks="10 20 30", unreadable_start="15", unreadable_end="25")],
            "нечитаемый",
        ),
        ([_label_row(peaks="20 10")], "возрастающими"),
        ([_label_row(action="unknown")], "action"),
        ([_label_row(reviewer="")], "reviewer"),
        ([_label_row(action="unreadable")], "без границ"),
        ([_label_row(unreadable_start="90", unreadable_end="120")], "вне окна"),
    ]
    for rows, match in cases:
        _write_labels(path, rows)
        with pytest.raises(ValueError, match=match):
            load_labels(path, windows)

    _write_labels(path, [_label_row(peaks="", action="", reviewer="")])
    assert load_labels(path, windows, allow_empty=True) == {}
    with pytest.raises(ValueError, match="не заполнена"):
        load_labels(path, windows)


def test_resolve_discrepancies():
    base = Label("W0001", "r1", (10, 20, 30), (), False, "accept")
    same = Label("W0001", "r2", (11, 20, 30), (), False, "accept")
    result = resolve_discrepancies({"W0001": base}, {"W0001": same})
    assert result["counts"] == {"total": 1, "agreed": 1, "disputed": 0}
    assert result["resolved"]["W0001"].peaks == (10, 20, 30)

    far = Label("W0001", "r2", (15, 20, 30), (), False, "accept")
    result = resolve_discrepancies({"W0001": base}, {"W0001": far})
    assert result["counts"]["disputed"] == 1
    assert result["disputed"][0]["reasons"] == ["peaks"]

    action = Label("W0001", "r2", (10, 20, 30), (), False, "reject")
    result = resolve_discrepancies({"W0001": base}, {"W0001": action})
    assert result["disputed"][0]["reasons"] == ["action"]

    unreadable = Label("W0001", "r2", (10, 20, 30), ((40, 50),), False, "accept")
    result = resolve_discrepancies({"W0001": base}, {"W0001": unreadable})
    assert result["disputed"][0]["reasons"] == ["unreadable"]

    result = resolve_discrepancies({"W0001": base}, {})
    assert result["disputed"][0]["reasons"] == ["missing"]
    assert result["counts"]["agreed"] == 0


def test_evaluate_without_labels():
    windows = {"W0001": {"fs": 100, "duration_s": 1.0}}
    result = evaluate_review({}, windows)
    assert result["labels_available"] is False
    assert result["status"] == "нет оценки"
    assert result["methods"] == {}
    result = evaluate_review(None, windows)
    assert result["labels_available"] is False


def test_evaluate_synthetic_metrics():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (100, 200, 300, 400, 500), (), False, "accept")
    proposals = {
        "W0001": {
            "perfect": {"peaks": (100, 200, 300, 400, 500)},
            "shifted": {"peaks": (100, 200, 300, 400, 510)},
            "missing": {"peaks": (100, 200, 400, 500)},
        }
    }
    result = evaluate_review(
        {"W0001": label}, windows, proposals=proposals, complete=True
    )
    assert result["labels_available"] is True
    perfect = result["methods"]["perfect"]
    assert perfect["counts"]["tp"] == 5
    assert perfect["metrics"]["se"] == {
        "numerator": 5,
        "denominator": 5,
        "value": 1.0,
        "status": "ok",
    }
    assert perfect["metrics"]["ppv"]["value"] == 1.0
    assert perfect["metrics"]["f1"]["value"] == 1.0
    assert perfect["metrics"]["mae"]["value"] == 0.0
    assert perfect["metrics"]["over50"]["value"] == 0.0
    assert perfect["metrics"]["coverage"]["value"] == 1.0
    assert perfect["metrics"]["wrong"]["value"] == 0.0

    shifted = result["methods"]["shifted"]
    assert shifted["counts"]["matched"] == 4
    assert shifted["counts"]["bad"] == 1
    assert shifted["metrics"]["mae"]["numerator"] == 100.0
    assert shifted["metrics"]["mae"]["denominator"] == 4
    assert shifted["metrics"]["mae"]["value"] == 25.0
    assert shifted["metrics"]["over50"]["value"] == 0.25
    assert shifted["metrics"]["wrong"]["value"] == 0.25

    missing = result["methods"]["missing"]
    assert missing["counts"]["tp"] == 4
    assert missing["counts"]["fn"] == 1
    assert missing["metrics"]["se"]["numerator"] == 4
    assert missing["metrics"]["se"]["denominator"] == 5
    assert missing["metrics"]["se"]["value"] == 0.8
    assert missing["metrics"]["coverage"]["value"] == 0.5


def test_evaluate_unreadable_and_accepted():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label(
        "W0001", "r1", (100, 200, 300, 400, 500), ((250, 350),), False, "accept"
    )
    proposals = {
        "W0001": {
            "m": {
                "peaks": (100, 200, 300, 400, 500),
                "accepted": (100, 200, 400, 500),
            }
        }
    }
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    assert data["counts"]["tp"] == 4
    assert data["counts"]["reference"] == 2
    assert data["counts"]["proposed"] == 2
    assert data["counts"]["accepted"] == 2
    assert data["counts"]["matched"] == 2
    assert data["metrics"]["coverage"]["value"] == 1.0
    assert data["metrics"]["retained"]["value"] == 1.0
    assert data["metrics"]["wrong"]["value"] == 0.0


def test_evaluate_empty_denominator_is_no_estimate():
    windows = {"W0001": {"fs": 100, "duration_s": 1.0, "n_samples": 100}}
    label = Label("W0001", "r1", (), (), False, "reject")
    proposals = {"W0001": {"m": {"peaks": ()}}}
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    metrics = result["methods"]["m"]["metrics"]
    assert metrics["se"]["value"] is None
    assert metrics["se"]["status"] == "нет оценки"
    assert metrics["mae"]["status"] == "нет оценки"
    assert metrics["coverage"]["status"] == "нет оценки"
