"""AppTest для режима «Слепая разметка»."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import plotly.graph_objects as go  # noqa: E402

from app import blind_mode, components, data_access, state  # noqa: E402
from vkr.review import (  # noqa: E402
    STATUS_COMPLETED,
    STATUS_UNFINISHED,
    load_labels,
)
from vkr.review_prepare import prepare_demo_copy  # noqa: E402
from vkr.review_session import ReviewSession  # noqa: E402

APP_PATH = str(CODE_ROOT / "app" / "app.py")


def _write_blind_run(
    run_dir: Path,
    *,
    n_windows: int = 48,
    fs: int = 125,
    duration_s: float = 30.0,
) -> None:
    """Создаёт изолированный синтетический слепой набор в tmp-каталоге."""
    blind = run_dir / "blind"
    blind.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(fs * duration_s))
    t = np.arange(n_samples, dtype=float) / fs
    rows: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for index in range(n_windows):
        window_id = f"W{index + 1:04d}"
        rows.append({"window_id": window_id, "fs": fs, "duration_s": duration_s})
        arrays[f"{window_id}_ecg"] = np.sin(2.0 * np.pi * 1.2 * t + index * 0.1)
    with (blind / "windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["window_id", "fs", "duration_s"])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(blind / "signals.npz", **arrays)


@pytest.fixture
def blind_env(tmp_path, monkeypatch):
    reviewers = tmp_path / "reviewers"
    (reviewers / "reviewer1").mkdir(parents=True)
    (reviewers / "reviewer2").mkdir(parents=True)
    _write_blind_run(tmp_path)
    monkeypatch.setattr(data_access, "MANUAL_REVIEW_DIR", tmp_path)
    monkeypatch.setattr(data_access, "BLIND_DIR", tmp_path / "blind")
    monkeypatch.setattr(data_access, "REVIEWERS_DIR", reviewers)
    monkeypatch.setattr(data_access, "PRIVATE_DIR", tmp_path / "private-missing")
    return tmp_path, reviewers


def _new_blind_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    at.radio(key="mode").set_value("blind").run()
    assert not at.exception
    return at


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _collect_text(value, out: list[str]) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            out.append(str(key))
            _collect_text(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_text(item, out)
    elif value is not None:
        out.append(str(value))


def _assert_no_leaks(spec: dict) -> None:
    fields: list[str] = []
    for trace in spec.get("data", []):
        for key in (
            "name",
            "hovertemplate",
            "hovertext",
            "text",
            "customdata",
            "legendgroup",
            "meta",
        ):
            if key in trace:
                _collect_text(trace[key], fields)
    layout = spec.get("layout", {})
    for key in ("title", "annotations", "shapes", "legend"):
        if key in layout:
            _collect_text(layout[key], fields)
    joined = "\n".join(fields).lower()
    for token in components.BLIND_FORBIDDEN_TOKENS:
        assert token not in joined, f"утечка {token!r} в полях графика"


def test_blind_mode_no_leaks_and_editor(blind_env):
    tmp_path, reviewers = blind_env
    windows = data_access.load_blind_windows()
    signals = data_access.load_blind_signals()
    assert set(next(iter(windows.values()))) == {
        "window_id",
        "fs",
        "duration_s",
        "n_samples",
    }
    assert all(set(item) == {"ecg"} for item in signals.values())

    at = _new_blind_app()
    assert "Слепая разметка" in [title.value for title in at.title]
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["Всего окон"] == "48"
    assert metrics["Завершено"] == "0"
    assert metrics["Незавершённых"] == "48"
    charts = at.get("plotly_chart")
    assert charts
    spec = json.loads(charts[0].proto.spec)
    _assert_no_leaks(spec)
    blind_state = {
        key: value
        for key, value in at.session_state.to_dict().items()
        if str(key).startswith("blind_")
    }
    state_text = str(blind_state).lower()
    for token in (
        "patient",
        "record",
        "split",
        "category",
        "reason",
        "quality",
        "segment",
        "ppg",
        "key.csv",
        "auto_peaks",
        "labels1",
        "labels2",
    ):
        assert token not in state_text, f"утечка {token!r} в session_state"
    assert all("private" not in str(key).lower() for key in blind_state)

    labels_path = reviewers / "reviewer1" / "labels.csv"
    at.number_input(key="blind_add_sample").set_value(500).run()
    at.button(key="blind_add_peak").click().run()
    assert not at.exception
    assert labels_path.exists()
    rows = _read_rows(labels_path)
    assert rows[0]["window_id"] == "W0001"
    assert rows[0]["peaks"] == "500"
    assert rows[0]["status"] == STATUS_UNFINISHED

    at.button(key="blind_move_1").click().run()
    assert not at.exception
    assert at.selectbox(key="blind_selected_peak_widget").value == 501
    assert _read_rows(labels_path)[0]["peaks"] == "501"

    at.button(key="blind_undo").click().run()
    assert not at.exception
    assert at.selectbox(key="blind_selected_peak_widget").value is None
    assert _read_rows(labels_path)[0]["peaks"] == "500"

    at.selectbox(key="blind_selected_peak_widget").set_value(500).run()
    at.button(key="blind_delete_peak").click().run()
    assert not at.exception
    assert _read_rows(labels_path)[0]["peaks"] == ""

    at.number_input(key="blind_unreadable_add_start").set_value(100).run()
    at.number_input(key="blind_unreadable_add_end").set_value(200).run()
    at.button(key="blind_add_unreadable").click().run()
    assert not at.exception
    row = _read_rows(labels_path)[0]
    assert row["unreadable_start"] == "100"
    assert row["unreadable_end"] == "200"

    at.text_area(key="blind_notes").set_value("тестовая заметка").run()
    assert not at.exception
    assert _read_rows(labels_path)[0]["notes"] == "тестовая заметка"

    at.number_input(key="blind_add_sample").set_value(600).run()
    at.button(key="blind_add_peak").click().run()
    at.button(key="blind_finish_completed").click().run()
    assert not at.exception
    row = _read_rows(labels_path)[0]
    assert row["status"] == STATUS_COMPLETED
    assert row["action"] == "accept"
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["Завершено"] == "1"
    assert metrics["Незавершённых"] == "47"
    assert any("Окно завершено" in item.value for item in at.info)
    assert all(button.key != "blind_undo" for button in at.button)

    at.selectbox(key="blind_reviewer").set_value("reviewer2").run()
    assert not at.exception
    labels2_path = reviewers / "reviewer2" / "labels.csv"
    at.number_input(key="blind_add_sample").set_value(700).run()
    at.button(key="blind_add_peak").click().run()
    at.button(key="blind_finish_completed").click().run()
    assert not at.exception
    assert labels2_path.exists()
    assert _read_rows(labels2_path)[0]["peaks"] == "700"
    assert _read_rows(labels_path)[0]["peaks"] == "600"


def test_blind_mode_sidebar_hides_algorithm_and_instruction_is_collapsed(blind_env):
    at = _new_blind_app()
    sidebar_text = "\n".join(
        item.value
        for attr in ("title", "caption", "markdown", "success", "warning", "info")
        for item in getattr(at.sidebar, attr)
    )
    for token in (
        "frozen_config",
        "v2_ecg",
        "0.60",
        "neurokit",
        "Apnea-ECG",
        "MIMIC",
        "порог",
        "детектор",
    ):
        assert token not in sidebar_text, f"утечка {token!r} в сайдбаре"
    assert "Слепой набор: есть." in sidebar_text

    markdown = "\n".join(item.value for item in at.markdown)
    assert "private/" not in markdown
    assert "key.csv" not in markdown

    at.checkbox(key="blind_show_instruction").set_value(True).run()
    assert not at.exception
    markdown = "\n".join(item.value for item in at.markdown)
    assert "private/" in markdown
    assert "key.csv" in markdown


def test_blind_mode_move_requires_selected_peak_and_ignores_same_sample(
    blind_env, monkeypatch
):
    tmp_path, reviewers = blind_env
    windows = data_access.load_blind_windows()
    session = ReviewSession(
        windows,
        reviewer="reviewer1",
        labels_path=reviewers / "reviewer1" / "labels.csv",
        load_existing=False,
    )
    session.add_peak("W0001", 500)
    fake_state: dict[str, object] = {}
    monkeypatch.setattr(blind_mode.st, "session_state", fake_state)

    message, selected = blind_mode._handle_selection(
        [{"customdata": [600, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=None,
        move_mode=True,
    )
    assert message == "Сначала выберите пик для переноса."
    assert selected is None
    assert tuple(session.current_state.peaks) == (500,)

    fake_state.clear()
    message, selected = blind_mode._handle_selection(
        [{"customdata": [500, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=500,
        move_mode=True,
    )
    assert message == "Пик уже на отсчёте 500."
    assert selected == 500
    assert tuple(session.current_state.peaks) == (500,)

    fake_state.clear()
    message, selected = blind_mode._handle_selection(
        [{"customdata": [600, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=500,
        move_mode=True,
    )
    assert message is not None and "Пик перенесён: 500 → 600" in message
    assert selected == 600
    assert tuple(session.current_state.peaks) == (600,)


def test_blind_mode_click_on_existing_peak_selects_it(blind_env, monkeypatch):
    _, reviewers = blind_env
    windows = data_access.load_blind_windows()
    session = ReviewSession(
        windows,
        reviewer="reviewer1",
        labels_path=reviewers / "reviewer1" / "labels.csv",
        load_existing=False,
    )
    session.add_peak("W0001", 500)
    fake_state: dict[str, object] = {}
    monkeypatch.setattr(blind_mode.st, "session_state", fake_state)

    # Событие от прозрачного слоя клика (kind=0) в точке существующего пика
    # выбирает пик, а не пытается добавить дубликат.
    message, selected = blind_mode._handle_selection(
        [{"customdata": [500, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=None,
        move_mode=False,
    )
    assert message == "Выбран пик 500 (4.00 с)."
    assert selected == 500
    assert tuple(session.current_state.peaks) == (500,)

    # Клик по маркеру может прийти от слоя клика с соседним отсчётом
    # (округление до пикселя): он выбирает ближайший существующий пик и не
    # добавляет ложный пик.
    fake_state.clear()
    message, selected = blind_mode._handle_selection(
        [{"customdata": [502, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=None,
        move_mode=False,
    )
    assert message == "Выбран пик 500 (4.00 с)."
    assert selected == 500
    assert tuple(session.current_state.peaks) == (500,)

    fake_state.clear()
    message, selected = blind_mode._handle_selection(
        [{"customdata": [500, 0]}],
        session,
        "W0001",
        125,
        3750,
        selected_peak=None,
        move_mode=True,
    )
    assert message == "Выбран пик 500 (4.00 с)."
    assert selected == 500
    assert tuple(session.current_state.peaks) == (500,)


def test_blind_mode_window_switch_resets_temporary_widgets(blind_env):
    at = _new_blind_app()
    at.number_input(key="blind_add_sample").set_value(500).run()
    at.number_input(key="blind_unreadable_add_start").set_value(100).run()
    at.number_input(key="blind_unreadable_add_end").set_value(200).run()
    at.button(key="blind_add_unreadable").click().run()
    assert not at.exception
    keys = set(at.session_state.to_dict())
    assert any(key.startswith("blind_edit_start_W0001_") for key in keys)

    at.selectbox(key=state.KEY_BLIND_WINDOW).set_value("W0002").run()
    assert not at.exception
    assert at.number_input(key="blind_add_sample").value == 0
    assert at.number_input(key="blind_unreadable_add_start").value == 0.0
    keys = set(at.session_state.to_dict())
    assert not any(key.startswith("blind_edit_") for key in keys)

    at.number_input(key="blind_unreadable_add_start").set_value(10).run()
    at.number_input(key="blind_unreadable_add_end").set_value(20).run()
    at.button(key="blind_add_unreadable").click().run()
    assert not at.exception
    keys = set(at.session_state.to_dict())
    assert any(key.startswith("blind_edit_start_W0002_") for key in keys)
    assert not any(key.startswith("blind_edit_start_W0001_") for key in keys)


def test_audit_blind_figure_detects_leaks_and_clean_figure_passes():
    clean = components.build_blind_figure(np.zeros(100), 125, "W0001", [10], [(20, 30)])
    assert components.audit_blind_figure(clean) == []
    assert clean.layout.clickmode == "event+select"

    leaking = go.Figure(go.Scatter(x=[0], y=[0], name="neurokit"))
    problems = components.audit_blind_figure(leaking)
    assert any("neurokit" in problem for problem in problems)


def test_blind_mode_blocks_switch_until_current_window_finished(blind_env):
    at = _new_blind_app()
    at.radio(key="mode").set_value("signal").run()
    assert not at.exception
    assert at.radio(key="mode").value == "blind"
    assert any("Нельзя перейти в «Разбор сигнала»" in item.value for item in at.warning)
    at.button(key="blind_finish_no_peaks").click().run()
    assert not at.exception
    at.radio(key="mode").set_value("signal").run()
    assert not at.exception
    assert at.radio(key="mode").value == "signal"


def test_blind_mode_empty_labels_and_missing_blind(blind_env, monkeypatch, tmp_path):
    _, reviewers = blind_env
    labels_path = reviewers / "reviewer1" / "labels.csv"
    labels_path.write_text("")
    at = _new_blind_app()
    assert any("пуст" in item.value for item in at.info)
    at.number_input(key="blind_add_sample").set_value(300).run()
    at.button(key="blind_add_peak").click().run()
    assert not at.exception
    assert _read_rows(labels_path)[0]["peaks"] == "300"

    monkeypatch.setattr(data_access, "MANUAL_REVIEW_DIR", tmp_path / "missing-run")
    monkeypatch.setattr(data_access, "BLIND_DIR", tmp_path / "missing-run" / "blind")
    at2 = AppTest.from_file(APP_PATH, default_timeout=120)
    at2.run()
    at2.radio(key="mode").set_value("blind").run()
    assert not at2.exception
    assert any("Слепой набор не найден" in item.value for item in at2.warning)


def _prepare_complete_labels(
    windows: dict[str, dict],
    reviewers: Path,
) -> None:
    for reviewer, disputed in (("reviewer1", False), ("reviewer2", True)):
        session = ReviewSession(
            windows,
            reviewer=reviewer,
            labels_path=reviewers / reviewer / "labels.csv",
            load_existing=False,
        )
        for index, window_id in enumerate(session.window_ids):
            sample = 200 if (disputed and index == 0) else 100
            session.add_peak(window_id, sample)
            session.finish_window(window_id, status=STATUS_COMPLETED)
        session.save()


def test_blind_mode_agreement_flow(blind_env):
    tmp_path, reviewers = blind_env
    windows = data_access.load_blind_windows()
    _prepare_complete_labels(windows, reviewers)
    at = _new_blind_app()
    assert not at.exception
    assert (tmp_path / "labels_resolved.csv").exists()
    assert (tmp_path / "discrepancies.json").exists()
    assert (tmp_path / "resolution_status.json").exists()
    assert (tmp_path / "resolution_history.jsonl").exists()
    disputed = json.loads((tmp_path / "discrepancies.json").read_text())
    assert len(disputed) == 1
    assert disputed[0]["window_id"] == "W0001"

    at.text_input(key="blind_resolved_by").set_value("auto").run()
    at.text_input(key="blind_resolution_note").set_value("проверено").run()
    at.button(key="blind_resolve_button").click().run()
    assert not at.exception
    assert any("resolved_by" in item.value for item in at.error)

    at.text_input(key="blind_resolved_by").set_value("Иван").run()
    at.radio(key="blind_resolution_choice").set_value("reviewer2").run()
    at.button(key="blind_resolve_button").click().run()
    assert not at.exception
    history = [
        json.loads(line)
        for line in (tmp_path / "resolution_history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    manual = [entry for entry in history if entry.get("event") == "manual_resolution"]
    assert manual
    assert manual[-1]["window_id"] == "W0001"
    assert manual[-1]["resolved_by"] == "Иван"
    assert manual[-1]["note"] == "проверено"
    assert json.loads((tmp_path / "discrepancies.json").read_text()) == []
    resolved = load_labels(tmp_path / "labels_resolved.csv", windows, allow_empty=True)
    assert "W0001" in resolved
    assert resolved["W0001"].peaks == (200,)


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("discrepancies.json", "{broken", "discrepancies.json"),
        ("resolution_status.json", "{broken", "resolution_status.json"),
        ("resolution_history.jsonl", "{broken\n", "resolution_history.jsonl"),
        ("labels_resolved.csv", "broken,header\n", "labels_resolved.csv"),
    ],
)
def test_blind_mode_corrupted_agreement_files_show_error(
    blind_env, filename, content, expected
):
    tmp_path, reviewers = blind_env
    windows = data_access.load_blind_windows()
    _prepare_complete_labels(windows, reviewers)
    at = _new_blind_app()
    assert not at.exception
    assert (tmp_path / filename).exists()
    (tmp_path / filename).write_text(content)
    at.run()
    assert not at.exception
    errors = "\n".join(item.value for item in at.error)
    assert expected in errors
    assert "повреждён" in errors or "неполный" in errors
    successes = "\n".join(item.value for item in at.success)
    assert "Расхождений нет" not in successes


def test_explicit_run_dir_has_priority_over_session_state(
    blind_env, monkeypatch, tmp_path
):
    run1, _ = blind_env
    run2 = tmp_path / "run2"
    _write_blind_run(run2, n_windows=2)
    for reviewer in ("reviewer1", "reviewer2"):
        (run2 / "reviewers" / reviewer).mkdir(parents=True)
    monkeypatch.delenv("VKR_ROLE", raising=False)
    monkeypatch.delenv("VKR_REVIEWER", raising=False)
    monkeypatch.setenv("VKR_RUN_DIR", str(run1))
    at = _new_blind_app()
    assert not at.exception
    at.session_state[state.KEY_RUN_DIR] = str(run2)
    at.run()
    assert not at.exception
    session = at.session_state[state.KEY_BLIND_SESSION]
    assert session.labels_path == run1 / "reviewers" / "reviewer1" / "labels.csv"
    assert at.session_state[state.KEY_RUN_DIR] == str(run1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_tree(root: Path) -> dict[str, str]:
    if not root.is_dir():
        return {}
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_save_draft_conflict_message_and_disk_preserved(blind_env, monkeypatch):
    tmp_path, reviewers = blind_env
    windows = data_access.load_blind_windows()
    labels_path = reviewers / "reviewer1" / "labels.csv"
    first = ReviewSession(
        windows,
        reviewer="reviewer1",
        labels_path=labels_path,
        load_existing=False,
    )
    second = ReviewSession(
        windows,
        reviewer="reviewer1",
        labels_path=labels_path,
        load_existing=False,
    )
    first.add_peak("W0001", 500)
    first.finish_window("W0001", status=STATUS_COMPLETED)
    first.save()
    second.add_peak("W0001", 700)
    fake_state: dict[str, object] = {
        state.KEY_BLIND_SESSION: second,
        state.KEY_BLIND_SESSION_KEY: "key",
    }
    monkeypatch.setattr(blind_mode.st, "session_state", fake_state)

    message = blind_mode._save_draft(second)
    assert message is not None
    assert "Конфликт сохранения" in message
    assert "другой вкладке" in message
    assert fake_state[state.KEY_BLIND_SESSION] is None
    disk = load_labels(labels_path, windows, allow_empty=True)
    assert disk["W0001"].status == STATUS_COMPLETED
    assert disk["W0001"].peaks == (500,)


def test_blind_mode_conflict_shows_message_and_preserves_finished(blind_env):
    tmp_path, reviewers = blind_env
    labels_path = reviewers / "reviewer1" / "labels.csv"
    tab1 = _new_blind_app()
    tab2 = _new_blind_app()

    tab1.number_input(key="blind_add_sample").set_value(500).run()
    tab1.button(key="blind_add_peak").click().run()
    tab1.button(key="blind_finish_completed").click().run()
    assert not tab1.exception
    assert _read_rows(labels_path)[0]["status"] == STATUS_COMPLETED

    tab2.number_input(key="blind_add_sample").set_value(700).run()
    tab2.button(key="blind_add_peak").click().run()
    assert not tab2.exception
    infos = "\n".join(item.value for item in tab2.info)
    assert "Конфликт сохранения" in infos
    assert "другой вкладке" in infos
    rows = _read_rows(labels_path)
    assert rows[0]["status"] == STATUS_COMPLETED
    assert rows[0]["peaks"] == "500"
    assert any("Окно завершено" in item.value for item in tab2.info)


def test_blind_mode_two_tabs_merge_different_windows(blind_env):
    tmp_path, reviewers = blind_env
    labels_path = reviewers / "reviewer1" / "labels.csv"
    tab1 = _new_blind_app()
    tab2 = _new_blind_app()

    tab1.number_input(key="blind_add_sample").set_value(500).run()
    tab1.button(key="blind_add_peak").click().run()
    tab1.button(key="blind_finish_completed").click().run()
    assert not tab1.exception

    tab2.selectbox(key=state.KEY_BLIND_WINDOW).set_value("W0002").run()
    tab2.number_input(key="blind_add_sample").set_value(600).run()
    tab2.button(key="blind_add_peak").click().run()
    assert not tab2.exception
    rows = {row["window_id"]: row for row in _read_rows(labels_path)}
    assert rows["W0001"]["status"] == STATUS_COMPLETED
    assert rows["W0001"]["peaks"] == "500"
    assert rows["W0002"]["peaks"] == "600"
    assert rows["W0002"]["status"] == STATUS_UNFINISHED


def test_get_session_cache_key_includes_run_dir_and_reviewer(
    blind_env, monkeypatch, tmp_path
):
    run1, reviewers = blind_env
    run2 = tmp_path / "run2"
    _write_blind_run(run2, n_windows=2)
    windows1 = data_access.load_blind_windows(run1)
    windows2 = data_access.load_blind_windows(run2)
    fake_state: dict[str, object] = {}
    monkeypatch.setattr(blind_mode.st, "session_state", fake_state)

    first, error = blind_mode._get_session(
        "reviewer1",
        windows1,
        reviewers / "reviewer1" / "labels.csv",
        run_dir=run1,
    )
    assert error is None and first is not None
    same, _ = blind_mode._get_session(
        "reviewer1",
        windows1,
        reviewers / "reviewer1" / "labels.csv",
        run_dir=run1,
    )
    assert same is first
    other_reviewer, _ = blind_mode._get_session(
        "reviewer2",
        windows1,
        reviewers / "reviewer2" / "labels.csv",
        run_dir=run1,
    )
    assert other_reviewer is not first
    other_run, _ = blind_mode._get_session(
        "reviewer1",
        windows2,
        run2 / "reviewers" / "reviewer1" / "labels.csv",
        run_dir=run2,
    )
    assert other_run is not first


def test_author_can_select_run_dir_in_sidebar(blind_env, monkeypatch, tmp_path):
    run1, _ = blind_env
    root = tmp_path / "code-root"
    next_dir = root / "results" / "next"
    run1_target = next_dir / "run1"
    run2_target = next_dir / "run2"
    _write_blind_run(run1_target, n_windows=2)
    _write_blind_run(run2_target, n_windows=2)
    for target in (run1_target, run2_target):
        (target / "reviewers" / "reviewer1").mkdir(parents=True)
        (target / "reviewers" / "reviewer2").mkdir(parents=True)
    monkeypatch.setattr(data_access, "CODE_ROOT", root)
    monkeypatch.setattr(data_access, "MANUAL_REVIEW_DIR", run1_target)
    monkeypatch.setattr(data_access, "DEMO_RUN_DIR", run2_target)
    monkeypatch.setattr(data_access, "BLIND_DIR", run1_target / "blind")
    monkeypatch.setattr(data_access, "PRIVATE_DIR", run1_target / "private")
    monkeypatch.setattr(data_access, "REVIEWERS_DIR", run1_target / "reviewers")

    at = _new_blind_app()
    at.number_input(key="blind_add_sample").set_value(500).run()
    at.button(key="blind_add_peak").click().run()
    assert not at.exception
    assert (run1_target / "reviewers" / "reviewer1" / "labels.csv").exists()

    at.selectbox(key=state.KEY_RUN_DIR_SELECT).set_value("results/next/run2").run()
    assert not at.exception
    session = at.session_state[state.KEY_BLIND_SESSION]
    assert session.labels_path == run2_target / "reviewers" / "reviewer1" / "labels.csv"
    at.number_input(key="blind_add_sample").set_value(600).run()
    at.button(key="blind_add_peak").click().run()
    assert not at.exception
    assert (
        _read_rows(run2_target / "reviewers" / "reviewer1" / "labels.csv")[0]["peaks"]
        == "600"
    )
    assert (
        _read_rows(run1_target / "reviewers" / "reviewer1" / "labels.csv")[0]["peaks"]
        == "500"
    )


def test_reviewer_role_isolated_from_other_profile_and_algorithm(
    blind_env, monkeypatch
):
    run_dir, reviewers = blind_env
    windows = data_access.load_blind_windows(run_dir)
    reviewer1_path = reviewers / "reviewer1" / "labels.csv"
    session1 = ReviewSession(
        windows,
        reviewer="reviewer1",
        labels_path=reviewer1_path,
        load_existing=False,
    )
    session1.add_peak("W0001", 123)
    session1.finish_window("W0001", status=STATUS_COMPLETED, notes="секрет reviewer1")
    session1.save()
    reviewer1_before = _sha256(reviewer1_path)

    monkeypatch.setenv("VKR_ROLE", "reviewer")
    monkeypatch.setenv("VKR_REVIEWER", "reviewer2")
    monkeypatch.setenv("VKR_RUN_DIR", str(run_dir))
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception

    assert all(radio.key != "mode" for radio in at.radio)
    assert all(box.key != "blind_reviewer" for box in at.selectbox)
    assert all(item.value != "Согласование" for item in at.subheader)
    page_text = "\n".join(
        item.value
        for attr in (
            "title",
            "caption",
            "markdown",
            "success",
            "warning",
            "info",
            "error",
            "subheader",
        )
        for item in getattr(at, attr)
    )
    assert "секрет reviewer1" not in page_text
    assert "reviewer1" not in page_text
    sidebar_text = "\n".join(
        item.value
        for attr in ("title", "caption", "markdown", "success", "warning", "info")
        for item in getattr(at.sidebar, attr)
    )
    for token in (
        "frozen_config",
        "v2_ecg",
        "0.60",
        "neurokit",
        "Apnea-ECG",
        "MIMIC",
        "порог",
        "детектор",
        "private",
        "key.csv",
        "ppg",
    ):
        assert token.lower() not in sidebar_text.lower(), f"утечка {token!r}"
    charts = at.get("plotly_chart")
    assert charts
    spec = json.loads(charts[0].proto.spec)
    _assert_no_leaks(spec)
    assert all(trace.get("name") != "Отметки" for trace in spec.get("data", []))
    blind_state = {
        key: value
        for key, value in at.session_state.to_dict().items()
        if str(key).startswith("blind_")
    }
    state_text = str(blind_state)
    assert "секрет reviewer1" not in state_text
    assert "reviewer1" not in state_text
    session = at.session_state[state.KEY_BLIND_SESSION]
    assert session.reviewer == "reviewer2"
    assert session.labels_path == reviewers / "reviewer2" / "labels.csv"

    at.number_input(key="blind_add_sample").set_value(500).run()
    at.button(key="blind_add_peak").click().run()
    assert not at.exception
    reviewer2_path = reviewers / "reviewer2" / "labels.csv"
    assert _read_rows(reviewer2_path)[0]["peaks"] == "500"
    assert _sha256(reviewer1_path) == reviewer1_before
    csv_text = blind_mode._labels_csv_text(session)
    assert "reviewer2" in csv_text
    assert "500" in csv_text
    assert "reviewer1" not in csv_text
    assert "123" not in csv_text

    restarted = AppTest.from_file(APP_PATH, default_timeout=120)
    restarted.run()
    assert not restarted.exception
    assert all(radio.key != "mode" for radio in restarted.radio)
    assert all(box.key != "blind_reviewer" for box in restarted.selectbox)
    restarted_session = restarted.session_state[state.KEY_BLIND_SESSION]
    assert restarted_session.reviewer == "reviewer2"
    assert restarted_session.labels_path == reviewer2_path
    assert restarted_session.labels(include_unfinished=True)["W0001"].peaks == (500,)
    restarted_text = "\n".join(
        item.value
        for attr in ("title", "caption", "markdown", "info", "warning", "error")
        for item in getattr(restarted, attr)
    )
    assert "секрет reviewer1" not in restarted_text
    assert "reviewer1" not in restarted_text


def test_reviewer_role_requires_run_dir_and_reviewer(blind_env, monkeypatch):
    run_dir, _ = blind_env
    monkeypatch.setenv("VKR_ROLE", "reviewer")
    monkeypatch.setenv("VKR_REVIEWER", "reviewer1")
    monkeypatch.delenv("VKR_RUN_DIR", raising=False)
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    errors = "\n".join(item.value for item in at.error)
    assert "рабочий каталог" in errors.lower()
    assert not at.get("plotly_chart")
    assert not at.metric

    monkeypatch.delenv("VKR_REVIEWER", raising=False)
    monkeypatch.setenv("VKR_RUN_DIR", str(run_dir))
    at2 = AppTest.from_file(APP_PATH, default_timeout=120)
    at2.run()
    assert not at2.exception
    errors2 = "\n".join(item.value for item in at2.error)
    assert "рецензент" in errors2.lower()
    assert not at2.get("plotly_chart")


def test_demo_role_uses_synthetic_set_and_keeps_working_files(
    blind_env, monkeypatch, tmp_path
):
    working_dir, _ = blind_env
    working_reviewers = working_dir / "reviewers"
    for reviewer in ("reviewer1", "reviewer2"):
        (working_reviewers / reviewer / "README.md").write_text(f"рабочий {reviewer}")
        (working_reviewers / reviewer / "labels_template.csv").write_text("window_id\n")
    working_before = _snapshot_tree(working_reviewers)

    demo_dir = tmp_path / "demo-run"
    prepare_demo_copy(demo_dir, n_windows=5, fs=100, duration_s=10.0, seed=7)
    monkeypatch.setattr(data_access, "DEMO_RUN_DIR", demo_dir)
    monkeypatch.setenv("VKR_ROLE", "demo")
    monkeypatch.delenv("VKR_RUN_DIR", raising=False)
    monkeypatch.delenv("VKR_REVIEWER", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    at.radio(key="mode").set_value("blind").run()
    assert not at.exception
    metrics = {item.label: item.value for item in at.metric}
    assert metrics["Всего окон"] == "5"

    for window_id in ("W0001", "W0002", "W0003", "W0004", "W0005"):
        at.selectbox(key=state.KEY_BLIND_WINDOW).set_value(window_id).run()
        at.number_input(key="blind_add_sample").set_value(500).run()
        at.button(key="blind_add_peak").click().run()
        at.button(key="blind_finish_completed").click().run()
        assert not at.exception

    at.selectbox(key="blind_reviewer").set_value("reviewer2").run()
    assert not at.exception
    for window_id in ("W0001", "W0002", "W0003", "W0004", "W0005"):
        at.selectbox(key=state.KEY_BLIND_WINDOW).set_value(window_id).run()
        sample = 600 if window_id == "W0001" else 500
        at.number_input(key="blind_add_sample").set_value(sample).run()
        at.button(key="blind_add_peak").click().run()
        at.button(key="blind_finish_completed").click().run()
        assert not at.exception

    assert (demo_dir / "labels_resolved.csv").exists()
    assert (demo_dir / "discrepancies.json").exists()
    disputed = json.loads((demo_dir / "discrepancies.json").read_text())
    assert [item["window_id"] for item in disputed] == ["W0001"]
    at.text_input(key="blind_resolved_by").set_value("Иван").run()
    at.button(key="blind_resolve_button").click().run()
    assert not at.exception
    assert json.loads((demo_dir / "discrepancies.json").read_text()) == []
    assert (demo_dir / "reviewers" / "reviewer1" / "labels.csv").exists()
    assert (demo_dir / "reviewers" / "reviewer2" / "labels.csv").exists()

    assert _snapshot_tree(working_reviewers) == working_before
