"""Тесты логики сессии ручной разметки, согласования и расчёта."""

from __future__ import annotations

import json
import threading
import time

import pytest

from vkr.review import (
    LABEL_VERSION,
    STATUS_COMPLETED,
    STATUS_COMPLETED_NO_PEAKS,
    STATUS_UNFINISHED,
    STATUS_UNREADABLE,
    Label,
    evaluate_review,
    load_labels,
    sha256_file,
    write_labels,
)
from vkr.review_session import (
    ReviewSession,
    SaveConflictError,
    load_resolution_history,
    record_resolution,
    resolve_reviewers,
    sample_to_time,
    time_to_sample,
    validate_complete_labels,
    verify_resolution_set,
)


def _windows() -> dict[str, dict[str, object]]:
    return {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 125, "duration_s": 4.0, "n_samples": 500},
        "W0003": {"fs": 100, "duration_s": 2.0, "n_samples": 200},
    }


def _one_window() -> dict[str, dict[str, object]]:
    return {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}


@pytest.mark.parametrize("fs", [100, 125, 250])
def test_time_sample_roundtrip(fs):
    for sample in (0, 1, fs, fs * 30 - 1):
        time_s = sample_to_time(sample, fs)
        assert time_to_sample(time_s, fs) == sample
    for time_s in (0.0, 0.01, 1.0, 29.99):
        sample = time_to_sample(time_s, fs)
        assert abs(sample_to_time(sample, fs) - time_s) <= 0.5 / fs + 1e-12
    assert time_to_sample(30.0, fs) == 30 * fs
    with pytest.raises(ValueError, match="отрицательным"):
        time_to_sample(-0.1, fs)
    with pytest.raises(ValueError, match="конечным"):
        time_to_sample(float("nan"), fs)
    with pytest.raises(ValueError, match="отрицательным"):
        sample_to_time(-1, fs)
    with pytest.raises(ValueError, match="целым"):
        sample_to_time(1.5, fs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="положительным"):
        time_to_sample(1.0, 0)


def test_full_session_path_and_resume(tmp_path):
    windows = _windows()
    labels_path = tmp_path / "reviewers" / "reviewer1" / "labels.csv"
    session = ReviewSession(windows, reviewer="reviewer1", labels_path=labels_path)
    assert session.current_window_id == "W0001"
    assert session.progress()["unfinished"] == 3
    assert session.progress()["complete"] is False

    for peak in (50, 130, 210, 290):
        session.add_peak("W0001", peak)
    assert session.current_state.peaks == [50, 130, 210, 290]
    session.move_peak("W0001", 290, 295)
    assert session.current_state.peaks == [50, 130, 210, 295]
    session.delete_peak("W0001", 295)
    assert session.current_state.peaks == [50, 130, 210]
    session.undo("W0001")
    assert session.current_state.peaks == [50, 130, 210, 295]
    session.undo("W0001")
    assert session.current_state.peaks == [50, 130, 210, 290]

    session.add_unreadable("W0001", 400, 450)
    assert session.current_state.unreadable == [(400, 450)]
    session.update_unreadable("W0001", 0, 410, 460)
    assert session.current_state.unreadable == [(410, 460)]
    session.delete_unreadable("W0001", 0)
    assert session.current_state.unreadable == []

    session.save_draft()
    assert labels_path.exists()
    loaded = load_labels(labels_path, windows, allow_empty=True)
    assert loaded["W0001"].status == STATUS_UNFINISHED
    assert loaded["W0001"].peaks == (50, 130, 210, 290)
    assert loaded["W0001"].fs == 100
    assert loaded["W0001"].label_version == LABEL_VERSION

    resumed = ReviewSession(windows, reviewer="reviewer1", labels_path=labels_path)
    assert resumed.current_state.peaks == [50, 130, 210, 290]
    assert resumed.current_state.status == STATUS_UNFINISHED
    resumed.finish_window("W0001", notes="ok")
    assert resumed.current_state.status == STATUS_COMPLETED
    assert resumed.current_state.action == "accept"

    resumed.go_to("W0002")
    resumed.finish_window("W0002")
    assert resumed.current_state.status == STATUS_COMPLETED_NO_PEAKS
    assert resumed.current_state.action == "reject"

    resumed.go_to("W0003")
    resumed.mark_unreadable("W0003", notes="no signal")
    assert resumed.current_state.status == STATUS_UNREADABLE
    assert resumed.current_state.unreadable == [(0, 200)]
    assert resumed.is_complete()
    resumed.save()

    reloaded = ReviewSession(windows, reviewer="reviewer1", labels_path=labels_path)
    assert reloaded.is_complete()
    with pytest.raises(ValueError, match="завершено"):
        reloaded.add_peak("W0001", 500)
    with pytest.raises(ValueError, match="завершено"):
        reloaded.finish_window("W0001")

    reloaded.go_to("W0002")
    assert reloaded.current_window_id == "W0002"
    assert reloaded.next_window().window_id == "W0003"
    with pytest.raises(ValueError, match="последнее"):
        reloaded.next_window()
    assert reloaded.previous_window().window_id == "W0002"
    reloaded.go_to("W0001")
    with pytest.raises(ValueError, match="первое"):
        reloaded.previous_window()

    export_path = tmp_path / "export.csv"
    reloaded.export(export_path)
    exported = load_labels(export_path, windows)
    assert set(exported) == {"W0001", "W0002", "W0003"}
    assert exported["W0001"].peaks == (50, 130, 210, 290)
    assert exported["W0002"].status == STATUS_COMPLETED_NO_PEAKS
    assert exported["W0003"].status == STATUS_UNREADABLE
    assert reloaded.validate()["ok"] is True


def test_undo_forbidden_for_finished_window(tmp_path):
    windows = _one_window()
    session = ReviewSession(windows, reviewer="r1", labels_path=tmp_path / "labels.csv")
    session.add_peak("W0001", 50)
    session.finish_window("W0001")
    with pytest.raises(ValueError, match="завершено"):
        session.undo("W0001")

    session2 = ReviewSession(
        windows, reviewer="r1", labels_path=tmp_path / "labels2.csv"
    )
    session2.mark_unreadable("W0001")
    with pytest.raises(ValueError, match="завершено"):
        session2.undo("W0001")


def test_duplicate_and_invalid_peak(tmp_path):
    session = ReviewSession(
        _one_window(), reviewer="r1", labels_path=tmp_path / "labels.csv"
    )
    session.add_peak("W0001", 50)
    with pytest.raises(ValueError, match="дубликат"):
        session.add_peak("W0001", 50)
    for bad in (-1, 1000, 1.5, "50", True):
        with pytest.raises(ValueError):
            session.add_peak("W0001", bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="не найден"):
        session.move_peak("W0001", 999, 100)
    with pytest.raises(ValueError, match="не найден"):
        session.delete_peak("W0001", 999)
    session.undo("W0001")
    assert session.current_state.peaks == []
    with pytest.raises(ValueError, match="нечего отменять"):
        session.undo("W0001")


def test_unreadable_validation(tmp_path):
    session = ReviewSession(
        _one_window(), reviewer="r1", labels_path=tmp_path / "labels.csv"
    )
    session.add_peak("W0001", 100)
    with pytest.raises(ValueError, match="содержит пики"):
        session.add_unreadable("W0001", 50, 150)
    session.add_unreadable("W0001", 200, 300)
    with pytest.raises(ValueError, match="пересекаются"):
        session.add_unreadable("W0001", 250, 350)
    with pytest.raises(ValueError, match="вне окна"):
        session.add_unreadable("W0001", 900, 1100)
    with pytest.raises(ValueError, match="некорректный"):
        session.add_unreadable("W0001", 300, 300)
    with pytest.raises(ValueError, match="попадает в нечитаемый"):
        session.add_peak("W0001", 250)
    with pytest.raises(ValueError, match="индекс"):
        session.update_unreadable("W0001", 5, 10, 20)
    with pytest.raises(ValueError, match="индекс"):
        session.delete_unreadable("W0001", 5)


def test_unfinished_window_rejected(tmp_path):
    windows = _windows()
    labels_path = tmp_path / "labels.csv"
    session = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    session.add_peak("W0001", 50)
    session.save()
    labels = load_labels(labels_path, windows, allow_empty=True)
    assert labels["W0001"].status == STATUS_UNFINISHED
    result = evaluate_review(
        labels,
        windows,
        proposals={
            "W0001": {"m": {"peaks": (50,), "decisions": ()}},
        },
    )
    assert result["labels_available"] is False
    assert result["status"] == "ожидается разметка"
    assert result["unfinished_windows"] == ["W0001", "W0002", "W0003"]
    assert result["missing_windows"] == []
    with pytest.raises(ValueError, match="не завершено"):
        validate_complete_labels(labels, windows)


def test_empty_file_validation(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="пустой файл"):
        load_labels(path)
    with pytest.raises(ValueError, match="пустой файл"):
        ReviewSession(_one_window(), reviewer="r1", labels_path=path)


def test_missed_peak_and_manual_count(tmp_path):
    windows = _one_window()
    session = ReviewSession(windows, reviewer="r1", labels_path=tmp_path / "labels.csv")
    for peak in (50, 130, 290):
        session.add_peak("W0001", peak)
    session.finish_window("W0001")
    labels = session.labels()
    proposals = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "decisions": ("accept", "accept", "accept"),
            }
        }
    }
    data = evaluate_review(labels, windows, proposals=proposals)["methods"]["m"]
    assert data["counts"]["tp"] == 3
    assert data["counts"]["fp"] == 1
    assert data["counts"]["fn"] == 0
    assert data["detector"]["metrics"]["ppv"]["value"] == pytest.approx(3 / 4)
    assert data["detector"]["metrics"]["se"]["value"] == 1.0
    assert "se" not in data["metrics"]
    assert data["peak_metrics_source"] == "detector"


def test_manual_count_and_filter_changes_issued_rr(tmp_path):
    windows = _one_window()
    session = ReviewSession(windows, reviewer="r1", labels_path=tmp_path / "labels.csv")
    for peak in (50, 130, 210, 290):
        session.add_peak("W0001", peak)
    session.finish_window("W0001")
    labels = session.labels()
    all_accept = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "decisions": ("accept", "accept", "accept"),
            }
        }
    }
    first_only = {
        "W0001": {
            "m": {
                "peaks": (50, 130, 210, 290),
                "decisions": ("accept", "reject", "reject"),
            }
        }
    }
    first = evaluate_review(labels, windows, proposals=all_accept)["methods"]["m"]
    second = evaluate_review(labels, windows, proposals=first_only)["methods"]["m"]
    assert first["detector"]["counts"] == second["detector"]["counts"]
    assert first["detector"]["metrics"] == second["detector"]["metrics"]
    assert first["counts"]["accepted"] == 3
    assert second["counts"]["accepted"] == 1
    assert first["metrics"]["coverage"]["value"] == 1.0
    assert second["metrics"]["coverage"]["value"] == pytest.approx(1 / 3)
    assert second["counts"]["proposed"] == 3
    assert second["counts"]["matched"] == 1
    assert second["counts"]["reference"] == 3
    assert second["metrics"]["mae"]["value"] == 0.0
    assert second["metrics"]["wrong"]["numerator"] == 0
    assert second["metrics"]["wrong"]["denominator"] == 1


def test_unreadable_region_excludes_crossing_interval(tmp_path):
    windows = _one_window()
    session = ReviewSession(windows, reviewer="r1", labels_path=tmp_path / "labels.csv")
    for peak in (100, 200, 400, 500):
        session.add_peak("W0001", peak)
    session.add_unreadable("W0001", 250, 350)
    session.finish_window("W0001")
    labels = session.labels()
    proposals = {
        "W0001": {
            "m": {
                "peaks": (100, 200, 400, 500),
                "decisions": ("accept", "accept", "accept"),
            }
        }
    }
    data = evaluate_review(labels, windows, proposals=proposals)["methods"]["m"]
    assert data["counts"]["reference"] == 2
    assert data["counts"]["proposed"] == 2
    assert data["counts"]["accepted"] == 2
    assert data["counts"]["matched"] == 2
    assert data["counts"]["gaps"] == 1
    assert data["metrics"]["coverage"]["value"] == 1.0


def test_two_reviewers_conflict_and_resolution_history(tmp_path):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    r1_path = tmp_path / "reviewers" / "reviewer1" / "labels.csv"
    r2_path = tmp_path / "reviewers" / "reviewer2" / "labels.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1_path)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2_path)
    for session in (s1, s2):
        for peak in (50, 130, 210):
            session.add_peak("W0001", peak)
        session.finish_window("W0001")
    for peak in (50, 130):
        s1.add_peak("W0002", peak)
    s1.finish_window("W0002")
    for peak in (50, 140):
        s2.add_peak("W0002", peak)
    s2.finish_window("W0002")
    s1.save()
    s2.save()

    out = tmp_path / "resolution"
    result = resolve_reviewers(windows, r1_path, r2_path, out)
    assert result["counts"]["total"] == 2
    assert result["counts"]["agreed"] == 1
    assert result["counts"]["disputed"] == 1
    assert result["counts"]["resolved"] == 1
    assert result["disputed"][0]["window_id"] == "W0002"
    assert "peaks" in result["disputed"][0]["reasons"]
    resolved = load_labels(out / "labels_resolved.csv", windows)
    assert set(resolved) == {"W0001"}
    assert resolved["W0001"].reviewer == "resolved"
    history = load_resolution_history(out / "resolution_history.jsonl")
    assert len(history) == 1
    assert history[0]["event"] == "agreed"
    assert history[0]["resolved_by"] == "agreement"
    assert history[0]["labels1"]["reviewer"] == "reviewer1"
    assert history[0]["labels2"]["reviewer"] == "reviewer2"

    res_label = Label(
        "W0002",
        "resolved",
        (50, 130),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    with pytest.raises(ValueError, match="resolved_by"):
        resolve_reviewers(
            windows,
            r1_path,
            r2_path,
            tmp_path / "res_no_human",
            resolutions={"W0002": res_label},
        )
    result2 = resolve_reviewers(
        windows,
        r1_path,
        r2_path,
        tmp_path / "res2",
        resolutions={"W0002": res_label},
        resolved_by="Иванов И.И.",
        note="проверено по ЭКГ",
    )
    assert result2["counts"]["disputed"] == 0
    assert result2["counts"]["resolved"] == 2
    assert result2["counts"]["manual_resolved"] == 1
    history2 = load_resolution_history(tmp_path / "res2" / "resolution_history.jsonl")
    assert [entry["event"] for entry in history2] == [
        "agreed",
        "manual_resolution",
    ]
    assert history2[1]["resolved_by"] == "Иванов И.И."
    assert history2[1]["note"] == "проверено по ЭКГ"
    assert history2[1]["labels1"]["reviewer"] == "reviewer1"
    assert history2[1]["labels2"]["reviewer"] == "reviewer2"
    resolved2 = load_labels(tmp_path / "res2" / "labels_resolved.csv", windows)
    assert resolved2["W0002"].reviewer == "resolved"

    out3 = tmp_path / "res3"
    resolve_reviewers(windows, r1_path, r2_path, out3)
    entry = record_resolution(
        out3,
        "W0002",
        res_label,
        windows=windows,
        resolved_by="Петров П.П.",
        note="исправлено",
    )
    assert entry["event"] == "manual_resolution"
    history3 = load_resolution_history(out3 / "resolution_history.jsonl")
    assert len(history3) == 2
    assert history3[-1]["resolved_by"] == "Петров П.П."
    resolved3 = load_labels(out3 / "labels_resolved.csv", windows)
    assert set(resolved3) == {"W0001", "W0002"}
    assert resolved3["W0002"].reviewer == "resolved"
    assert json.loads((out3 / "discrepancies.json").read_text()) == []


def test_resolve_reviewers_rejects_unfinished(tmp_path):
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s1.add_peak("W0001", 50)
    s1.save()
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    s2.add_peak("W0001", 50)
    s2.finish_window("W0001")
    s2.save()
    with pytest.raises(ValueError, match="не завершено"):
        resolve_reviewers(windows, r1, r2, tmp_path / "out")


def test_resolve_reviewers_rejects_empty_file(tmp_path):
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    r1.write_text("")
    r2.write_text("")
    with pytest.raises(ValueError, match="пустой файл"):
        resolve_reviewers(windows, r1, r2, tmp_path / "out")


def test_reviewer_files_independent(tmp_path):
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    assert s2.progress()["finished"] == 0
    with pytest.raises(ValueError, match="принадлежит рецензенту"):
        ReviewSession(windows, reviewer="reviewer2", labels_path=r1)


def test_statuses_and_csv_fields_roundtrip(tmp_path):
    windows = _windows()
    labels = {
        "W0001": Label(
            "W0001",
            "r1",
            (50, 130),
            (),
            False,
            "",
            fs=100,
            label_version=LABEL_VERSION,
            status=STATUS_UNFINISHED,
        ),
        "W0002": Label(
            "W0002",
            "r1",
            (50, 130),
            (),
            False,
            "accept",
            fs=125,
            label_version=LABEL_VERSION,
            status=STATUS_COMPLETED,
        ),
        "W0003": Label(
            "W0003",
            "r1",
            (),
            (),
            False,
            "reject",
            fs=100,
            label_version=LABEL_VERSION,
            status=STATUS_COMPLETED_NO_PEAKS,
        ),
    }
    path = tmp_path / "labels.csv"
    from vkr.review import write_labels

    write_labels(path, labels, extended=True)
    header = path.read_text().splitlines()[0].split(",")
    assert "fs" in header
    assert "label_version" in header
    assert "status" in header
    loaded = load_labels(path, windows)
    assert loaded["W0001"].status == STATUS_UNFINISHED
    assert loaded["W0001"].fs == 100
    assert loaded["W0001"].label_version == LABEL_VERSION
    assert loaded["W0002"].status == STATUS_COMPLETED
    assert loaded["W0002"].fs == 125
    assert loaded["W0003"].status == STATUS_COMPLETED_NO_PEAKS

    unreadable = Label(
        "W0001",
        "r1",
        (),
        ((0, 1000),),
        False,
        "unreadable",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_UNREADABLE,
    )
    write_labels(path, {"W0001": unreadable}, extended=True)
    loaded_unreadable = load_labels(path, windows)
    assert loaded_unreadable["W0001"].status == STATUS_UNREADABLE
    assert loaded_unreadable["W0001"].unreadable == ((0, 1000),)

    bad_cases = [
        (
            Label(
                "W0001",
                "r1",
                (),
                (),
                False,
                "accept",
                fs=100,
                status=STATUS_COMPLETED,
            ),
            "completed без пиков",
        ),
        (
            Label(
                "W0001",
                "r1",
                (50,),
                (),
                False,
                "reject",
                fs=100,
                status=STATUS_COMPLETED_NO_PEAKS,
            ),
            "completed_no_peaks с пиками",
        ),
        (
            Label(
                "W0001",
                "r1",
                (),
                (),
                False,
                "unreadable",
                fs=100,
                status=STATUS_UNREADABLE,
            ),
            "unreadable без границ",
        ),
        (
            Label(
                "W0001",
                "r1",
                (50,),
                (),
                False,
                "accept",
                fs=125,
                status=STATUS_COMPLETED,
            ),
            "не совпадает с окном",
        ),
    ]
    for label, match in bad_cases:
        write_labels(path, {"W0001": label}, extended=True)
        with pytest.raises(ValueError, match=match):
            load_labels(path, windows)


def test_resolve_reviewers_status_file(tmp_path):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    for session in (s1, s2):
        for peak in (50, 130):
            session.add_peak("W0001", peak)
        session.finish_window("W0001")
    for peak in (50, 130):
        s1.add_peak("W0002", peak)
    s1.finish_window("W0002")
    for peak in (50, 140):
        s2.add_peak("W0002", peak)
    s2.finish_window("W0002")
    s1.save()
    s2.save()
    out = tmp_path / "resolution"
    result = resolve_reviewers(windows, r1, r2, out)
    assert result["status"] == "есть расхождения"
    assert result["disputed_windows"] == ["W0002"]
    status = json.loads((out / "resolution_status.json").read_text())
    assert status["status"] == "есть расхождения"
    assert status["disputed_windows"] == ["W0002"]
    assert status["missing_windows"] == []


# --- 1.1: атомарное сохранение, блокировка и слияние при конфликтах ---


def test_save_merges_concurrent_changes(tmp_path):
    """Две сессии одного файла: изменения разных окон сливаются."""
    windows = _windows()
    labels_path = tmp_path / "labels.csv"
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    # s2 загружена до сохранения s1 и не знает о W0001
    s2.add_peak("W0002", 100)
    s2.finish_window("W0002")
    s2.save()
    labels = load_labels(labels_path, windows, allow_empty=True)
    assert labels["W0001"].status == STATUS_COMPLETED
    assert labels["W0001"].peaks == (50,)
    assert labels["W0002"].status == STATUS_COMPLETED
    assert labels["W0002"].peaks == (100,)
    # сессия s2 подтянула версию W0001 с диска
    assert s2._windows["W0001"].peaks == [50]
    assert s2._windows["W0001"].status == STATUS_COMPLETED


def test_save_conflict_same_window(tmp_path):
    """Одно окно изменено в двух сессиях — SaveConflictError, диск сохранён."""
    windows = _one_window()
    labels_path = tmp_path / "labels.csv"
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    s2.add_peak("W0001", 130)
    s2.finish_window("W0001")
    with pytest.raises(SaveConflictError) as exc_info:
        s2.save()
    err = exc_info.value
    assert err.window_id == "W0001"
    assert err.disk_label is not None
    assert err.disk_label.peaks == (50,)
    assert err.local_label.peaks == (130,)
    assert "W0001" in err.message
    labels = load_labels(labels_path, windows, allow_empty=True)
    assert labels["W0001"].peaks == (50,)
    assert labels["W0001"].status == STATUS_COMPLETED


def test_save_atomic_no_temp_left_on_error(tmp_path, monkeypatch):
    """При ошибке записи исходный файл не меняется, временных файлов нет."""
    windows = _one_window()
    labels_path = tmp_path / "labels.csv"
    session = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    session.add_peak("W0001", 50)
    session.save()
    original = labels_path.read_bytes()

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", broken_replace)
    session.add_peak("W0001", 130)
    with pytest.raises(OSError, match="disk full"):
        session.save()
    assert labels_path.read_bytes() == original
    leftovers = [
        p.name for p in labels_path.parent.iterdir() if not p.name.endswith(".lock")
    ]
    assert leftovers == ["labels.csv"]


def test_save_draft_merges_like_save(tmp_path):
    """save_draft проходит через то же слияние, что и save."""
    windows = _windows()
    labels_path = tmp_path / "labels.csv"
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    s2.add_peak("W0002", 100)
    s2.save_draft("W0002")
    labels = load_labels(labels_path, windows, allow_empty=True)
    assert labels["W0001"].peaks == (50,)
    assert labels["W0002"].peaks == (100,)


# --- 1.3: идемпотентность согласования ---


def test_resolve_reviewers_idempotent_rerun(tmp_path):
    """Повторный запуск с теми же входами: история не дублируется,
    ручные разрешения и авторы сохраняются."""
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    for session in (s1, s2):
        for peak in (50, 130):
            session.add_peak("W0001", peak)
        session.finish_window("W0001")
    s1.add_peak("W0002", 50)
    s1.finish_window("W0002")
    s2.add_peak("W0002", 140)
    s2.finish_window("W0002")
    s1.save()
    s2.save()
    out = tmp_path / "resolution"
    result = resolve_reviewers(windows, r1, r2, out)
    assert result["disputed_windows"] == ["W0002"]
    res_label = Label(
        "W0002",
        "resolved",
        (50,),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    record_resolution(
        out, "W0002", res_label, windows=windows, resolved_by="Иванов И.И."
    )
    assert len(load_resolution_history(out / "resolution_history.jsonl")) == 2

    # Повторный запуск с теми же входами
    result2 = resolve_reviewers(windows, r1, r2, out)
    assert result2["status"] == "ok"
    assert result2["disputed_windows"] == []
    assert result2["version"] == 1
    history = load_resolution_history(out / "resolution_history.jsonl")
    assert [entry["event"] for entry in history] == ["agreed", "manual_resolution"]
    assert history[1]["resolved_by"] == "Иванов И.И."
    resolved = load_labels(out / "labels_resolved.csv", windows)
    assert set(resolved) == {"W0001", "W0002"}
    assert resolved["W0002"].peaks == (50,)
    status = json.loads((out / "resolution_status.json").read_text())
    assert status["version"] == 1
    assert status["input_sha256"]["labels1"] == sha256_file(r1)
    assert status["input_sha256"]["labels2"] == sha256_file(r2)


def test_resolve_reviewers_input_change_requires_new_version(tmp_path):
    """Изменённые входы: по умолчанию ошибка, с allow_input_change — новая
    версия с архивом прежней."""
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    for session in (s1, s2):
        session.add_peak("W0001", 50)
        session.finish_window("W0001")
    s1.save()
    s2.save()
    out = tmp_path / "resolution"
    result = resolve_reviewers(windows, r1, r2, out)
    assert result["version"] == 1

    new_label1 = Label(
        "W0001",
        "reviewer1",
        (50, 130),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    new_label2 = Label(
        "W0001",
        "reviewer2",
        (50, 130),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    write_labels(r1, {"W0001": new_label1})
    write_labels(r2, {"W0001": new_label2})

    with pytest.raises(ValueError, match="изменились"):
        resolve_reviewers(windows, r1, r2, out)
    # Файлы прежней версии не тронуты
    status = json.loads((out / "resolution_status.json").read_text())
    assert status["version"] == 1

    result2 = resolve_reviewers(windows, r1, r2, out, allow_input_change=True)
    assert result2["version"] == 2
    assert result2["status"] == "ok"
    for name in (
        "labels_resolved.v1.csv",
        "discrepancies.v1.json",
        "resolution_history.v1.jsonl",
        "resolution_status.v1.json",
    ):
        assert (out / name).exists(), name
    status2 = json.loads((out / "resolution_status.json").read_text())
    assert status2["version"] == 2
    assert status2["input_sha256"]["labels1"] == sha256_file(r1)
    history = load_resolution_history(out / "resolution_history.jsonl")
    assert [entry["event"] for entry in history] == ["agreed"]


def test_resolve_reviewers_rejects_same_file(tmp_path):
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    with pytest.raises(ValueError, match="разными файлами"):
        resolve_reviewers(windows, r1, r1, tmp_path / "out")


def test_resolve_reviewers_rejects_same_reviewer(tmp_path):
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    same_reviewer = Label(
        "W0001",
        "reviewer1",
        (50,),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    write_labels(r2, {"W0001": same_reviewer})
    with pytest.raises(ValueError, match="различаться"):
        resolve_reviewers(windows, r1, r2, tmp_path / "out")


def test_resolve_reviewers_identical_peaks_different_reviewers(tmp_path):
    """Одинаковые пики у двух разных рецензентов — согласие, не ошибка."""
    windows = _one_window()
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    for session in (s1, s2):
        for peak in (50, 130, 210, 290):
            session.add_peak("W0001", peak)
        session.finish_window("W0001")
    s1.save()
    s2.save()
    out = tmp_path / "resolution"
    result = resolve_reviewers(windows, r1, r2, out)
    assert result["status"] == "ok"
    assert result["counts"]["agreed"] == 1
    assert result["disputed_windows"] == []


# --- регрессии ревью ядра ---


def _conflict_reviewers(tmp_path):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    s1 = ReviewSession(windows, reviewer="reviewer1", labels_path=r1)
    s2 = ReviewSession(windows, reviewer="reviewer2", labels_path=r2)
    for session in (s1, s2):
        for peak in (50, 130):
            session.add_peak("W0001", peak)
        session.finish_window("W0001")
    s1.add_peak("W0002", 50)
    s1.finish_window("W0002")
    s2.add_peak("W0002", 140)
    s2.finish_window("W0002")
    s1.save()
    s2.save()
    return windows, r1, r2


def test_save_concurrent_threads_no_lost_update(tmp_path, monkeypatch):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    labels_path = tmp_path / "labels.csv"
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s2.add_peak("W0002", 100)
    s2.finish_window("W0002")
    import vkr.review_session as review_session_mod

    original_write_labels = review_session_mod.write_labels

    def slow_write_labels(*args, **kwargs):
        time.sleep(0.05)
        return original_write_labels(*args, **kwargs)

    monkeypatch.setattr(review_session_mod, "write_labels", slow_write_labels)
    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def worker(session):
        try:
            barrier.wait(timeout=5)
            session.save()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(session,)) for session in (s1, s2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    labels = load_labels(labels_path, windows, allow_empty=True)
    assert labels["W0001"].peaks == (50,)
    assert labels["W0002"].peaks == (100,)


def test_save_old_csv_without_status_no_false_conflict(tmp_path):
    windows = _one_window()
    labels_path = tmp_path / "labels.csv"
    old_label = Label("W0001", "r1", (50, 130), (), False, "accept")
    write_labels(labels_path, {"W0001": old_label}, extended=False)
    assert "status" not in labels_path.read_text().splitlines()[0]
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.save()
    s2.save()
    labels = load_labels(labels_path, windows)
    assert labels["W0001"].peaks == (50, 130)
    assert labels["W0001"].status == STATUS_COMPLETED


def test_save_conflict_does_not_mutate_session_state(tmp_path):
    windows = {
        "W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
        "W0002": {"fs": 100, "duration_s": 10.0, "n_samples": 1000},
    }
    labels_path = tmp_path / "labels.csv"
    s1 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s2 = ReviewSession(windows, reviewer="r1", labels_path=labels_path)
    s1.add_peak("W0001", 50)
    s1.finish_window("W0001")
    s1.save()
    s2.add_peak("W0002", 100)
    s2.finish_window("W0002")
    s1.add_peak("W0002", 130)
    s1.finish_window("W0002")
    s1.save()
    before = {wid: s2._windows[wid].snapshot() for wid in windows}
    with pytest.raises(SaveConflictError) as exc_info:
        s2.save()
    assert exc_info.value.window_id == "W0002"
    after = {wid: s2._windows[wid].snapshot() for wid in windows}
    assert after == before
    assert s2._windows["W0001"].peaks == []
    assert s2._windows["W0001"].status == STATUS_UNFINISHED


def test_verify_resolution_set_checks_resolved_hash_status_and_history(tmp_path):
    windows, r1, r2 = _conflict_reviewers(tmp_path)
    out = tmp_path / "resolution"
    resolve_reviewers(windows, r1, r2, out)
    res_label = Label(
        "W0002",
        "resolved",
        (50,),
        (),
        False,
        "accept",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_COMPLETED,
    )
    record_resolution(out, "W0002", res_label, windows=windows, resolved_by="Иванов")
    kwargs = {
        "resolved_path": out / "labels_resolved.csv",
        "discrepancies_path": out / "discrepancies.json",
        "status_path": out / "resolution_status.json",
        "history_path": out / "resolution_history.jsonl",
        "labels1_path": r1,
        "labels2_path": r2,
    }
    check = verify_resolution_set(**kwargs)
    assert check["disputed_windows"] == []
    status_path = out / "resolution_status.json"
    status = json.loads(status_path.read_text())
    assert status["resolved_sha256"] == sha256_file(out / "labels_resolved.csv")

    resolved_path = out / "labels_resolved.csv"
    original_resolved = resolved_path.read_bytes()
    resolved_path.write_bytes(original_resolved.replace(b"50", b"51", 1))
    with pytest.raises(ValueError, match="labels_resolved.csv изменён"):
        verify_resolution_set(**kwargs)
    resolved_path.write_bytes(original_resolved)

    original_status = status_path.read_text()
    status["resolved_windows"] = ["W0001"]
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    with pytest.raises(ValueError, match="разрешённых окон"):
        verify_resolution_set(**kwargs)
    status["resolved_windows"] = ["W0001", "W0002"]
    status["status"] = "есть расхождения"
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    with pytest.raises(ValueError, match="status"):
        verify_resolution_set(**kwargs)
    status_path.write_text(original_status)

    history_path = out / "resolution_history.jsonl"
    original_history = history_path.read_text()
    lines = [line for line in original_history.splitlines() if line.strip()]
    filtered = [
        line for line in lines if json.loads(line).get("event") != "manual_resolution"
    ]
    assert len(filtered) == len(lines) - 1
    history_path.write_text("".join(line + "\n" for line in filtered))
    with pytest.raises(ValueError, match="нет записи о разрешении окна W0002"):
        verify_resolution_set(**kwargs)
    history_path.write_text(original_history)
    assert verify_resolution_set(**kwargs)["disputed_windows"] == []


def test_resolve_reviewers_mapping_empty_resolved_by_uses_global(tmp_path):
    windows, r1, r2 = _conflict_reviewers(tmp_path)
    out = tmp_path / "resolution"
    result = resolve_reviewers(
        windows,
        r1,
        r2,
        out,
        resolutions={
            "W0002": {
                "peaks": [50],
                "unreadable": [],
                "action": "accept",
                "status": "completed",
                "resolved_by": "",
                "note": "выбрано",
            }
        },
        resolved_by="Иванов И.И.",
    )
    assert result["counts"]["disputed"] == 0
    history = load_resolution_history(out / "resolution_history.jsonl")
    manual = [entry for entry in history if entry["event"] == "manual_resolution"]
    assert len(manual) == 1
    assert manual[0]["resolved_by"] == "Иванов И.И."
    assert manual[0]["note"] == "выбрано"


@pytest.mark.parametrize(
    ("status", "action"),
    [
        (STATUS_COMPLETED, "reject"),
        (STATUS_COMPLETED_NO_PEAKS, "accept"),
        (STATUS_UNREADABLE, "accept"),
    ],
)
def test_resolve_reviewers_rejects_inconsistent_status_action(tmp_path, status, action):
    windows, r1, r2 = _conflict_reviewers(tmp_path)
    payload = {
        "peaks": [50] if status == STATUS_COMPLETED else [],
        "unreadable": [(0, 1000)] if status == STATUS_UNREADABLE else [],
        "action": action,
        "status": status,
        "resolved_by": "Иванов",
    }
    with pytest.raises(ValueError, match="несовместим"):
        resolve_reviewers(
            windows,
            r1,
            r2,
            tmp_path / "resolution",
            resolutions={"W0002": payload},
        )


def test_resolve_reviewers_accepts_completed_correct(tmp_path):
    windows, r1, r2 = _conflict_reviewers(tmp_path)
    result = resolve_reviewers(
        windows,
        r1,
        r2,
        tmp_path / "resolution",
        resolutions={
            "W0002": {
                "peaks": [50],
                "unreadable": [],
                "action": "correct",
                "status": "completed",
                "resolved_by": "Иванов",
            }
        },
    )
    assert result["counts"]["disputed"] == 0


@pytest.mark.parametrize("allow_incomplete", [False, True])
def test_resolve_reviewers_rejects_partial_unreadable_agreement(
    tmp_path, allow_incomplete
):
    windows = {"W0001": {"fs": 100, "duration_s": 10.0, "n_samples": 1000}}
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    label1 = Label(
        "W0001",
        "reviewer1",
        (),
        ((0, 100),),
        False,
        "unreadable",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_UNREADABLE,
    )
    label2 = Label(
        "W0001",
        "reviewer2",
        (),
        ((0, 100),),
        False,
        "unreadable",
        fs=100,
        label_version=LABEL_VERSION,
        status=STATUS_UNREADABLE,
    )
    write_labels(r1, {"W0001": label1})
    write_labels(r2, {"W0001": label2})
    with pytest.raises(ValueError, match="нечитаемый участок на всё окно"):
        resolve_reviewers(
            windows,
            r1,
            r2,
            tmp_path / "out",
            allow_incomplete=allow_incomplete,
        )
