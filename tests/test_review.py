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
    assert result["status"] == "ожидается разметка"
    assert result["methods"] == {}
    result = evaluate_review(None, windows)
    assert result["labels_available"] is False
    assert result["status"] == "ожидается разметка"


def test_evaluate_synthetic_metrics():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (100, 200, 300, 400, 500), (), False, "accept")
    proposals = {
        "W0001": {
            "perfect": {
                "peaks": (100, 200, 300, 400, 500),
                "accepted": (100, 200, 300, 400, 500),
            },
            "shifted": {
                "peaks": (100, 200, 300, 400, 510),
                "accepted": (100, 200, 300, 400, 510),
            },
            "missing": {
                "peaks": (100, 200, 400, 500),
                "accepted": (100, 200, 400, 500),
            },
        }
    }
    result = evaluate_review(
        {"W0001": label}, windows, proposals=proposals, complete=True
    )
    assert result["labels_available"] is True
    perfect = result["methods"]["perfect"]
    assert perfect["counts"]["tp"] == 5
    assert perfect["detector"]["metrics"]["se"] == {
        "numerator": 5,
        "denominator": 5,
        "value": 1.0,
        "status": "ok",
    }
    assert perfect["detector"]["metrics"]["ppv"]["value"] == 1.0
    assert perfect["detector"]["metrics"]["f1"]["value"] == 1.0
    assert perfect["metrics"]["mae"]["value"] == 0.0
    assert perfect["metrics"]["over50"]["value"] == 0.0
    assert perfect["metrics"]["coverage"]["value"] == 1.0
    assert perfect["metrics"]["wrong"]["value"] == 0.0
    assert "se" not in perfect["metrics"]
    assert "ppv" not in perfect["metrics"]
    assert "f1" not in perfect["metrics"]
    assert perfect["peak_metrics_source"] == "detector"
    assert perfect["filtered"]["peak_metrics_source"] == "detector"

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
    assert missing["detector"]["metrics"]["se"]["numerator"] == 4
    assert missing["detector"]["metrics"]["se"]["denominator"] == 5
    assert missing["detector"]["metrics"]["se"]["value"] == 0.8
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
    proposals = {"W0001": {"m": {"peaks": (), "accepted": ()}}}
    result = evaluate_review({"W0001": label}, windows, proposals=proposals)
    data = result["methods"]["m"]
    metrics = data["metrics"]
    assert data["detector"]["metrics"]["se"]["value"] is None
    assert data["detector"]["metrics"]["se"]["status"] == "нет оценки"
    assert "se" not in metrics
    assert metrics["mae"]["status"] == "нет оценки"
    assert metrics["coverage"]["status"] == "нет оценки"


def test_retained_vs_coverage_and_lost_correct():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (50, 130, 210, 290), (), False, "accept")
    # Детектор пропустил последний пик: все выданные RR приняты, но покрытие 2/3.
    missed = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210),
                "decisions": ("accept", "accept"),
            }
        }
    }
    data = evaluate_review({"W0001": label}, windows, proposals=missed)["methods"]["m"]
    metrics = data["metrics"]
    assert metrics["retained"]["numerator"] == 2
    assert metrics["retained"]["denominator"] == 2
    assert metrics["retained"]["value"] == 1.0
    assert metrics["accepted_share"] == metrics["retained"]
    assert metrics["coverage"]["numerator"] == 2
    assert metrics["coverage"]["denominator"] == 3
    assert metrics["coverage"]["value"] == pytest.approx(2 / 3)
    assert metrics["retained_detector"]["value"] == 1.0
    assert metrics["lost_correct"]["value"] == 0.0

    # Отклонён верный RR и принят несопоставленный: retained и coverage разные.
    mixed = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290, 400),
                "decisions": ("accept", "reject", "accept", "accept"),
            }
        }
    }
    data2 = evaluate_review({"W0001": label}, windows, proposals=mixed)["methods"]["m"]
    counts = data2["counts"]
    assert counts["proposed"] == 4
    assert counts["accepted"] == 3
    assert counts["rejected"] == 1
    assert counts["matched"] == 2
    assert counts["reference"] == 3
    assert counts["detector_matched"] == 3
    metrics2 = data2["metrics"]
    assert metrics2["retained"]["value"] == pytest.approx(3 / 4)
    assert metrics2["coverage"]["value"] == pytest.approx(2 / 3)
    assert metrics2["retained_detector"]["value"] == pytest.approx(2 / 3)
    assert metrics2["lost_correct"]["numerator"] == 1
    assert metrics2["lost_correct"]["denominator"] == 3
    assert metrics2["lost_correct"]["value"] == pytest.approx(1 / 3)


def test_lost_correct_counts_only_correct_rr():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (50, 130, 210), (), False, "accept")
    # Все три найденных пика в допуске ±100 мс. RR (50, 136) длиннее
    # эталонного (50, 130) на 60 мс — ошибочный; RR (136, 216) точен.
    peaks = (50, 136, 216)

    remove_bad = {"W0001": {"m": {"peaks": peaks, "decisions": ("reject", "accept")}}}
    data_bad = evaluate_review({"W0001": label}, windows, proposals=remove_bad)[
        "methods"
    ]["m"]
    assert data_bad["detector"]["counts"]["detector_matched"] == 2
    assert data_bad["detector"]["counts"]["detector_bad"] == 1
    assert data_bad["counts"]["matched"] == 1
    assert data_bad["counts"]["bad"] == 0
    assert data_bad["metrics"]["lost_correct"]["numerator"] == 0
    assert data_bad["metrics"]["lost_correct"]["denominator"] == 1
    assert data_bad["metrics"]["lost_correct"]["value"] == 0.0
    assert data_bad["metrics"]["wrong"]["value"] == 0.0

    remove_correct = {
        "W0001": {"m": {"peaks": peaks, "decisions": ("accept", "reject")}}
    }
    data_correct = evaluate_review({"W0001": label}, windows, proposals=remove_correct)[
        "methods"
    ]["m"]
    assert data_correct["detector"]["counts"]["detector_bad"] == 1
    assert data_correct["counts"]["matched"] == 1
    assert data_correct["counts"]["bad"] == 1
    assert data_correct["metrics"]["lost_correct"]["numerator"] == 1
    assert data_correct["metrics"]["lost_correct"]["denominator"] == 1
    assert data_correct["metrics"]["lost_correct"]["value"] == 1.0
    assert data_correct["metrics"]["wrong"]["value"] == 1.0


def test_bad_and_detector_bad_ignore_unmatched_pairs():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (50, 130, 210), (), False, "accept")
    proposals = {
        "W0001": {
            "m": {
                "peaks": (50, 136, 216, 400),
                "decisions": ("accept", "accept", "accept"),
            }
        }
    }
    data = evaluate_review({"W0001": label}, windows, proposals=proposals)["methods"][
        "m"
    ]
    assert data["detector"]["counts"]["detector_matched"] == 2
    assert data["detector"]["counts"]["detector_bad"] == 1
    assert data["counts"]["matched"] == 2
    assert data["counts"]["bad"] == 1
    assert data["counts"]["accepted"] == 3
    assert data["counts"]["unmatched_accepted"] == 1
    assert data["metrics"]["wrong"]["numerator"] == 2
    assert data["metrics"]["wrong"]["denominator"] == 3
    assert data["metrics"]["wrong"]["value"] == pytest.approx(2 / 3)
    assert data["metrics"]["lost_correct"]["numerator"] == 0
    assert data["metrics"]["lost_correct"]["denominator"] == 1


def test_lost_correct_boundary_50ms_is_correct():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (50, 130, 210), (), False, "accept")
    # Ошибка ровно 50 мс (5 отсчётов при 100 Гц) считается верной.
    peaks = (50, 135, 215)
    proposals = {"W0001": {"m": {"peaks": peaks, "decisions": ("accept", "reject")}}}
    data = evaluate_review({"W0001": label}, windows, proposals=proposals)["methods"][
        "m"
    ]
    assert data["detector"]["counts"]["detector_matched"] == 2
    assert data["detector"]["counts"]["detector_bad"] == 0
    assert data["counts"]["matched"] == 1
    assert data["counts"]["bad"] == 0
    assert data["metrics"]["lost_correct"]["numerator"] == 1
    assert data["metrics"]["lost_correct"]["denominator"] == 2
    assert data["metrics"]["lost_correct"]["value"] == pytest.approx(0.5)


def test_lost_correct_no_correct_rr_is_no_estimate():
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    label = Label("W0001", "r1", (50, 150, 250), (), False, "accept")
    # Оба RR длиннее эталона на 60 мс; все пики в допуске ±100 мс.
    peaks = (44, 150, 256)
    proposals = {"W0001": {"m": {"peaks": peaks, "decisions": ("accept", "reject")}}}
    data = evaluate_review({"W0001": label}, windows, proposals=proposals)["methods"][
        "m"
    ]
    assert data["detector"]["counts"]["detector_matched"] == 2
    assert data["detector"]["counts"]["detector_bad"] == 2
    assert data["counts"]["matched"] == 1
    assert data["counts"]["bad"] == 1
    assert data["metrics"]["lost_correct"]["value"] is None
    assert data["metrics"]["lost_correct"]["status"] == "нет оценки"


def test_lost_correct_aggregate_sums_source_counts():
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0003": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    labels = {
        "W0001": Label("W0001", "r1", (50, 130, 210), (), False, "accept"),
        "W0002": Label("W0002", "r1", (50, 130, 210), (), False, "accept"),
        "W0003": Label("W0003", "r1", (50, 130, 210), (), False, "accept"),
    }
    proposals = {
        "W0001": {"m": {"peaks": (50, 136, 216), "decisions": ("reject", "accept")}},
        "W0002": {"m": {"peaks": (50, 136, 216), "decisions": ("accept", "reject")}},
        "W0003": {"m": {"peaks": (50, 130, 210), "decisions": ("accept", "accept")}},
    }
    data = evaluate_review(labels, windows, proposals=proposals)["methods"]["m"]
    assert data["detector"]["counts"]["detector_matched"] == 6
    assert data["detector"]["counts"]["detector_bad"] == 2
    assert data["counts"]["matched"] == 4
    assert data["counts"]["bad"] == 1
    assert data["metrics"]["lost_correct"]["numerator"] == 1
    assert data["metrics"]["lost_correct"]["denominator"] == 4
    assert data["metrics"]["lost_correct"]["value"] == pytest.approx(0.25)
    assert data["metrics"]["lost_matched"]["numerator"] == 2
    assert data["metrics"]["lost_matched"]["denominator"] == 6
    assert data["metrics"]["lost_matched"]["value"] == pytest.approx(1 / 3)


def test_as_label_parsing_and_mixed_old_new_status():
    old = {
        "window_id": "W0001",
        "reviewer": "r1",
        "peaks": "10 20 30",
        "unreadable_start": "",
        "unreadable_end": "",
        "corrected": "false",
        "action": "accept",
        "notes": "",
        "fs": " ",
        "label_version": "v1",
        "status": "COMPLETED",
    }
    new = Label(
        "W0001",
        "r2",
        (10, 20, 30),
        (),
        False,
        "accept",
        fs=None,
        label_version="v1",
        status="completed",
    )
    result = resolve_discrepancies({"W0001": old}, {"W0001": new})
    assert result["counts"] == {"total": 1, "agreed": 1, "disputed": 0}
    resolved = result["resolved"]["W0001"]
    assert resolved.peaks == (10, 20, 30)
    assert resolved.corrected is False
    assert resolved.fs is None
    assert resolved.status == "completed"

    old_legacy = Label("W0001", "r1", (10, 20, 30), (), False, "accept")
    new_completed = Label(
        "W0001", "r2", (10, 20, 30), (), False, "accept", status="completed"
    )
    assert (
        resolve_discrepancies({"W0001": old_legacy}, {"W0001": new_completed})[
            "counts"
        ]["agreed"]
        == 1
    )

    old_no_peaks = Label("W0001", "r1", (), (), False, "reject")
    new_no_peaks = Label(
        "W0001",
        "r2",
        (),
        (),
        False,
        "reject",
        status="completed_no_peaks",
    )
    assert (
        resolve_discrepancies({"W0001": old_no_peaks}, {"W0001": new_no_peaks})[
            "counts"
        ]["agreed"]
        == 1
    )

    old_unreadable = Label("W0001", "r1", (), ((0, 100),), False, "unreadable")
    new_unreadable = Label(
        "W0001",
        "r2",
        (),
        ((0, 100),),
        False,
        "unreadable",
        status="unreadable",
    )
    assert (
        resolve_discrepancies({"W0001": old_unreadable}, {"W0001": new_unreadable})[
            "counts"
        ]["agreed"]
        == 1
    )

    mismatch = Label(
        "W0001",
        "r2",
        (10, 20, 30),
        (),
        False,
        "accept",
        status="completed_no_peaks",
    )
    result_mismatch = resolve_discrepancies({"W0001": old_legacy}, {"W0001": mismatch})
    assert result_mismatch["counts"]["disputed"] == 1
    assert "status" in result_mismatch["disputed"][0]["reasons"]


def test_evaluate_partial_labels_and_missing():
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    proposals = {
        "W0001": {"m": {"peaks": (50, 130), "decisions": ("accept",)}},
        "W0002": {"m": {"peaks": (50, 130), "decisions": ("accept",)}},
    }
    label1 = Label("W0001", "r1", (50, 130), (), False, "accept")
    result = evaluate_review({"W0001": label1}, windows, proposals=proposals)
    assert result["status"] == "частичная разметка"
    assert result["windows"] == 1
    assert result["windows_labeled"] == 1
    assert result["windows_total"] == 2
    assert result["missing_windows"] == ["W0002"]
    assert result["unfinished_windows"] == []
    assert result["methods"]["m"]["counts"]["proposed"] == 1

    unfinished = Label("W0001", "r1", (50,), (), False, "", status="unfinished")
    label2 = Label("W0002", "r1", (50, 130), (), False, "accept")
    result2 = evaluate_review(
        {"W0001": unfinished, "W0002": label2}, windows, proposals=proposals
    )
    assert result2["status"] == "частичная разметка"
    assert result2["windows"] == 1
    assert result2["unfinished_windows"] == ["W0001"]
    assert result2["missing_windows"] == []
    assert result2["methods"]["m"]["counts"]["proposed"] == 1

    result3 = evaluate_review({"W0001": unfinished}, windows, proposals=proposals)
    assert result3["labels_available"] is False
    assert result3["status"] == "ожидается разметка"
    assert result3["unfinished_windows"] == ["W0001"]
    assert result3["missing_windows"] == ["W0002"]
    assert result3["methods"] == {}


def test_evaluate_empty_proposals_error(tmp_path):
    windows = {"W0001": {"fs": 100, "duration_s": 1.0, "n_samples": 100}}
    label = Label("W0001", "r1", (50,), (), False, "accept")
    with pytest.raises(ValueError, match="нет предложений методов"):
        evaluate_review({"W0001": label}, windows, proposals={})
    path = tmp_path / "empty.csv"
    path.write_text("window_id,method,peaks,accepted,decisions\n")
    from vkr.review import load_proposals

    with pytest.raises(ValueError, match="пустой файл предложений"):
        load_proposals(path)


def test_aggregate_mixed_decisions_and_gap():
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    labels = {
        "W0001": Label("W0001", "r1", (50, 130, 210), (), False, "accept"),
        "W0002": Label("W0002", "r1", (50, 130, 210), (), False, "accept"),
    }
    proposals = {
        "W0001": {"m": {"peaks": (50, 130, 210), "decisions": ("accept", "reject")}},
        "W0002": {"m": {"peaks": (50, 130, 210)}},
    }
    result = evaluate_review(labels, windows, proposals=proposals)
    data = result["methods"]["m"]
    assert data["status"] == "частичный агрегат"
    assert data["has_decisions"] is True
    assert data["filtered"]["windows_with_decisions"] == 1
    assert data["filtered"]["windows_without_decisions"] == 1
    assert data["counts"]["proposed"] == 2
    assert data["counts"]["accepted"] == 1
    assert data["detector"]["counts"]["proposed"] == 4

    gap = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "decisions": ("accept", "gap", "accept"),
            }
        }
    }
    label = Label("W0001", "r1", (50, 130, 210, 290), (), False, "accept")
    data2 = evaluate_review({"W0001": label}, windows, proposals=gap)["methods"]["m"]
    assert data2["counts"]["proposed"] == 2
    assert data2["counts"]["accepted"] == 2
    assert data2["counts"]["gaps"] == 1
    assert data2["counts"]["matched"] == 2
    assert data2["counts"]["reference"] == 3
    assert data2["detector"]["counts"]["proposed"] == 2
