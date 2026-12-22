"""Режим «Слепая разметка»: только blind-материалы и независимые метки."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import streamlit as st

from app import components, data_access, state
from vkr.review import (
    FINISHED_STATUSES,
    SESSION_LABEL_COLUMNS,
    STATUS_COMPLETED,
    STATUS_COMPLETED_NO_PEAKS,
    STATUS_UNFINISHED,
    STATUS_UNREADABLE,
    Label,
    label_coverage,
    label_to_row,
    load_labels,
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
)

_SELECTED_PEAK_WIDGET = "blind_selected_peak_widget"


def _on_selected_peak_change() -> None:
    st.session_state[state.KEY_BLIND_SELECTED_PEAK] = st.session_state.get(
        _SELECTED_PEAK_WIDGET
    )
    # Ручная смена выбранного пика сбрасывает дедупликацию кликов по графику,
    # чтобы повторный клик по той же точке снова обрабатывался.
    st.session_state[state.KEY_BLIND_LAST_SELECTION] = None


STATUS_RU = {
    STATUS_UNFINISHED: "незавершённое",
    STATUS_COMPLETED: "завершено (есть пики)",
    STATUS_COMPLETED_NO_PEAKS: "завершено без пиков",
    STATUS_UNREADABLE: "полностью нечитаемо",
}


def _status_ru(status: str) -> str:
    return STATUS_RU.get(status, status)


def _labels_csv_text(session: ReviewSession) -> str:
    labels = session.labels(include_unfinished=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SESSION_LABEL_COLUMNS)
    writer.writeheader()
    for window_id in sorted(labels):
        writer.writerow(label_to_row(labels[window_id]))
    return buffer.getvalue()


def _save_draft(session: ReviewSession) -> str | None:
    try:
        session.save_draft()
    except SaveConflictError as exc:
        # Диск не тронут: версия другой вкладки/сессии сохранена. Сбрасываем
        # кэш сессии, чтобы следующий rerun перечитал актуальное состояние.
        st.session_state[state.KEY_BLIND_SESSION] = None
        st.session_state[state.KEY_BLIND_SESSION_KEY] = None
        return (
            f"Конфликт сохранения: окно {exc.window_id} изменено в другой вкладке "
            "или сессии. Завершённая работа на диске сохранена и не перезаписана; "
            "изменения этой сессии не записаны. Состояние перечитано с диска — "
            "проверьте окно и повторите действие при необходимости."
        )
    except (OSError, ValueError) as exc:
        return f"Не удалось сохранить черновик: {exc}"
    return None


def _reset_window_widgets() -> None:
    """Сбрасывает временные виджеты при смене окна или рецензента."""
    st.session_state[state.KEY_BLIND_SELECTED_PEAK] = None
    st.session_state[state.KEY_BLIND_LAST_SELECTION] = None
    st.session_state.pop(state.KEY_BLIND_MOVE_MODE, None)
    st.session_state.pop("blind_add_sample", None)
    st.session_state.pop("blind_edit_unreadable_index", None)
    st.session_state.pop("blind_unreadable_add_start", None)
    st.session_state.pop("blind_unreadable_add_end", None)
    st.session_state.pop("blind_unreadable_units_last", None)
    for key in list(st.session_state.keys()):
        if str(key).startswith("blind_edit_"):
            st.session_state.pop(key, None)


def _get_session(
    reviewer: str,
    windows: Mapping[str, Mapping[str, Any]],
    labels_path: Path,
    run_dir: Path | None = None,
) -> tuple[ReviewSession | None, str | None]:
    key = f"{run_dir}:{reviewer}:{labels_path}"
    if (
        st.session_state.get(state.KEY_BLIND_SESSION_KEY) == key
        and st.session_state.get(state.KEY_BLIND_SESSION) is not None
    ):
        return st.session_state[state.KEY_BLIND_SESSION], None
    warning: str | None = None
    try:
        if labels_path.exists() and labels_path.stat().st_size == 0:
            session = ReviewSession(
                windows,
                reviewer=reviewer,
                labels_path=labels_path,
                load_existing=False,
            )
            warning = (
                f"Файл меток {labels_path.name} пуст (0 байт); создана новая "
                "сессия. Сохранение черновика создаст корректный CSV."
            )
        else:
            session = ReviewSession(
                windows,
                reviewer=reviewer,
                labels_path=labels_path,
                load_existing=True,
            )
    except (OSError, ValueError) as exc:
        return (
            None,
            f"Не удалось загрузить файл меток {labels_path}: {exc}. "
            "Завершённая работа не перезаписывается.",
        )
    previous_window = st.session_state.get(state.KEY_BLIND_WINDOW)
    if previous_window in session.window_ids:
        session.go_to(previous_window)
    st.session_state[state.KEY_BLIND_SESSION] = session
    st.session_state[state.KEY_BLIND_SESSION_KEY] = key
    st.session_state[state.KEY_BLIND_WINDOW] = session.current_window_id
    _reset_window_widgets()
    st.session_state[state.KEY_BLIND_NOTES] = session.current_state.notes
    if warning:
        state.flash(state.KEY_BLIND_FLASH, warning)
    return session, None


def _handle_selection(
    points: Sequence[Mapping[str, Any]],
    session: ReviewSession,
    window_id: str,
    fs: int,
    n_samples: int,
    selected_peak: int | None,
    move_mode: bool,
) -> tuple[str | None, int | None]:
    if not points:
        return None, selected_peak
    signature = tuple(
        (
            point.get("curve_number"),
            point.get("point_index"),
            str(point.get("customdata")),
        )
        for point in points
    )
    if st.session_state.get(state.KEY_BLIND_LAST_SELECTION) == signature:
        return None, selected_peak
    st.session_state[state.KEY_BLIND_LAST_SELECTION] = signature
    point = points[0]
    custom = point.get("customdata")
    if isinstance(custom, (list, tuple)) and len(custom) >= 2:
        try:
            sample = int(custom[0])
            kind = int(custom[1])
        except TypeError, ValueError:
            return None, selected_peak
    else:
        try:
            sample = int(round(float(point.get("x")) * fs))
            kind = 0
        except TypeError, ValueError:
            return None, selected_peak
    sample = max(0, min(sample, n_samples - 1))
    peaks = session.current_state.peaks
    if kind == 1:
        if sample in peaks:
            return f"Выбран пик {sample} ({sample_to_time(sample, fs):.2f} с).", sample
        return None, selected_peak
    # Клик по уже отмеченному пику (в т.ч. когда событие пришло от
    # прозрачного слоя клика, а не от маркера) выбирает этот пик, а не
    # пытается добавить дубликат. Допуск в 40 мс покрывает округление
    # координаты клика до ближайшего отсчёта на экране.
    tolerance = max(2, int(round(0.04 * fs)))
    nearest: int | None = None
    for peak in peaks:
        if abs(peak - sample) <= tolerance and (
            nearest is None or abs(peak - sample) < abs(nearest - sample)
        ):
            nearest = peak
    if nearest is not None:
        if move_mode and selected_peak == nearest:
            return f"Пик уже на отсчёте {nearest}.", selected_peak
        return (
            f"Выбран пик {nearest} ({sample_to_time(nearest, fs):.2f} с).",
            nearest,
        )
    if move_mode and selected_peak is None:
        return "Сначала выберите пик для переноса.", selected_peak
    if move_mode and selected_peak is not None:
        if sample == selected_peak:
            return f"Пик уже на отсчёте {sample}.", selected_peak
        try:
            session.move_peak(window_id, selected_peak, sample)
        except ValueError as exc:
            return f"Не удалось перенести пик: {exc}", selected_peak
        error = _save_draft(session)
        if error:
            return error, sample
        return (
            f"Пик перенесён: {selected_peak} → {sample} "
            f"({sample_to_time(sample, fs):.2f} с).",
            sample,
        )
    try:
        session.add_peak(window_id, sample)
    except ValueError as exc:
        return f"Не удалось добавить пик: {exc}", selected_peak
    error = _save_draft(session)
    if error:
        return error, sample
    return (
        f"Добавлен пик {sample} ({sample_to_time(sample, fs):.2f} с).",
        sample,
    )


def _unreadable_values(
    units: str,
    fs: int,
    n_samples: int,
    start_sample: int,
    end_sample: int,
) -> tuple[float, float]:
    if units == "секунды":
        return (
            sample_to_time(start_sample, fs),
            sample_to_time(end_sample, fs),
        )
    return float(start_sample), float(end_sample)


def _to_samples(
    units: str, fs: int, start_value: float, end_value: float
) -> tuple[int, int]:
    if units == "секунды":
        return time_to_sample(start_value, fs), time_to_sample(end_value, fs)
    return int(round(start_value)), int(round(end_value))


def _render_unreadable_editor(
    session: ReviewSession,
    window_id: str,
    fs: int,
    n_samples: int,
    notes: str,
) -> None:
    current = session.current_state
    st.markdown("**Нечитаемые участки**")
    if current.unreadable:
        for index, (start, end) in enumerate(current.unreadable):
            cols = st.columns([5, 1])
            cols[0].write(
                f"№{index}: [{start}, {end}) отсч. = "
                f"{sample_to_time(start, fs):.2f}–{sample_to_time(end, fs):.2f} с"
            )
            if cols[1].button("Удалить", key=f"blind_del_unreadable_{index}"):
                try:
                    session.delete_unreadable(window_id, index)
                except ValueError as exc:
                    state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
                else:
                    error = _save_draft(session)
                    state.flash(
                        state.KEY_BLIND_FLASH,
                        error or "Нечитаемый участок удалён.",
                    )
                st.rerun()
    else:
        st.caption("Нечитаемых участков нет.")
    units = st.radio(
        "Единицы ввода нечитаемого участка",
        ["отсчёты", "секунды"],
        key=state.KEY_BLIND_UNREADABLE_UNITS,
        horizontal=True,
    )
    last_units = st.session_state.get("blind_unreadable_units_last")
    if last_units != units:
        st.session_state["blind_unreadable_units_last"] = units
        default_start, default_end = _unreadable_values(
            units, fs, n_samples, 0, min(n_samples, fs)
        )
        st.session_state["blind_unreadable_add_start"] = default_start
        st.session_state["blind_unreadable_add_end"] = default_end
    max_value = float(n_samples) if units == "отсчёты" else n_samples / fs
    step = 1.0 if units == "отсчёты" else 0.1
    if "blind_unreadable_add_start" not in st.session_state:
        st.session_state["blind_unreadable_add_start"] = 0.0
    if "blind_unreadable_add_end" not in st.session_state:
        st.session_state["blind_unreadable_add_end"] = (
            float(min(n_samples, fs))
            if units == "отсчёты"
            else float(min(1.0, n_samples / fs))
        )
    add_cols = st.columns(3)
    add_start = add_cols[0].number_input(
        "Начало (добавить)",
        min_value=0.0,
        max_value=max_value,
        step=step,
        key="blind_unreadable_add_start",
    )
    add_end = add_cols[1].number_input(
        "Конец (добавить)",
        min_value=0.0,
        max_value=max_value,
        step=step,
        key="blind_unreadable_add_end",
    )
    try:
        start_sample, end_sample = _to_samples(units, fs, add_start, add_end)
        add_cols[2].caption(
            f"В отсчётах: [{start_sample}, {end_sample}); "
            f"время: {sample_to_time(max(0, start_sample), fs):.2f}–"
            f"{sample_to_time(max(0, end_sample), fs):.2f} с"
        )
    except ValueError as exc:
        add_cols[2].caption(f"Ошибка перевода: {exc}")
    if st.button("Добавить нечитаемый участок", key="blind_add_unreadable"):
        try:
            start_sample, end_sample = _to_samples(units, fs, add_start, add_end)
            session.add_unreadable(window_id, start_sample, end_sample)
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or f"Добавлен нечитаемый участок [{start_sample}, {end_sample}).",
            )
        st.rerun()
    if current.unreadable:
        st.markdown("**Исправить нечитаемый участок**")
        edit_options = list(range(len(current.unreadable)))
        if st.session_state.get("blind_edit_unreadable_index") not in edit_options:
            st.session_state["blind_edit_unreadable_index"] = edit_options[0]
        edit_index = st.selectbox(
            "Участок",
            edit_options,
            key="blind_edit_unreadable_index",
            format_func=lambda idx: (
                f"№{idx}: [{current.unreadable[idx][0]}, {current.unreadable[idx][1]})"
            ),
        )
        edit_start_sample, edit_end_sample = current.unreadable[int(edit_index)]
        edit_default_start, edit_default_end = _unreadable_values(
            units, fs, n_samples, edit_start_sample, edit_end_sample
        )
        edit_cols = st.columns(3)
        edit_start = edit_cols[0].number_input(
            "Начало (изменить)",
            min_value=0.0,
            max_value=max_value,
            value=float(edit_default_start),
            step=step,
            key=f"blind_edit_start_{window_id}_{edit_index}_{units}",
        )
        edit_end = edit_cols[1].number_input(
            "Конец (изменить)",
            min_value=0.0,
            max_value=max_value,
            value=float(edit_default_end),
            step=step,
            key=f"blind_edit_end_{window_id}_{edit_index}_{units}",
        )
        if edit_cols[2].button("Обновить участок", key="blind_update_unreadable"):
            try:
                new_start, new_end = _to_samples(units, fs, edit_start, edit_end)
                session.update_unreadable(
                    window_id, int(edit_index), new_start, new_end
                )
            except ValueError as exc:
                state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
            else:
                error = _save_draft(session)
                state.flash(
                    state.KEY_BLIND_FLASH,
                    error or f"Нечитаемый участок обновлён: [{new_start}, {new_end}).",
                )
            st.rerun()
    if st.button("Отметить всё окно нечитаемым", key="blind_mark_unreadable"):
        try:
            session.mark_unreadable(window_id, notes=notes)
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or "Окно отмечено как полностью нечитаемое.",
            )
        st.rerun()


def _render_editor(
    session: ReviewSession,
    window_id: str,
    ecg: np.ndarray,
    fs: int,
    n_samples: int,
    reviewer: str,
) -> None:
    current = session.current_state
    finished = current.status in FINISHED_STATUSES
    st.markdown(
        f"**Окно {window_id}** · статус: **{_status_ru(current.status)}** · "
        f"fs={fs} Гц · отсчётов: {n_samples} · "
        f"пиков: {len(current.peaks)} · нечитаемых участков: "
        f"{len(current.unreadable)}"
    )
    selected_peak = st.session_state.get(state.KEY_BLIND_SELECTED_PEAK)
    if selected_peak not in current.peaks:
        selected_peak = None
        st.session_state[state.KEY_BLIND_SELECTED_PEAK] = None
    move_mode = bool(st.session_state.get(state.KEY_BLIND_MOVE_MODE, False))
    points = components.render_blind_chart(
        ecg,
        fs,
        window_id,
        current.peaks,
        current.unreadable,
        key="blind_chart",
        selected_peak=selected_peak,
        move_mode=move_mode and not finished,
    )
    if not finished and points:
        message, new_selected = _handle_selection(
            points,
            session,
            window_id,
            fs,
            n_samples,
            selected_peak,
            move_mode,
        )
        if message:
            state.flash(state.KEY_BLIND_FLASH, message)
        if new_selected != selected_peak:
            st.session_state[state.KEY_BLIND_SELECTED_PEAK] = new_selected
        if message:
            st.rerun()
    if finished:
        st.info(
            "Окно завершено; изменения запрещены. Завершённая работа "
            "сохраняется при повторном открытии."
        )
        if current.notes:
            st.markdown(f"**Заметки:** {current.notes}")
        st.download_button(
            "Скачать labels.csv",
            data=_labels_csv_text(session),
            file_name=f"labels_{reviewer}.csv",
            mime="text/csv",
            key="blind_download_finished",
        )
        return
    st.caption(
        "Клик по кривой ЭКГ добавляет пик в ближайший отсчёт; клик по "
        "отметке выбирает пик. Координаты хранятся в исходных отсчётах."
    )
    peak_options: list[int | None] = [None, *current.peaks]
    if st.session_state.get(state.KEY_BLIND_SELECTED_PEAK) not in peak_options:
        st.session_state[state.KEY_BLIND_SELECTED_PEAK] = None
    st.session_state[_SELECTED_PEAK_WIDGET] = st.session_state.get(
        state.KEY_BLIND_SELECTED_PEAK
    )
    st.selectbox(
        "Выбранный пик",
        peak_options,
        key=_SELECTED_PEAK_WIDGET,
        on_change=_on_selected_peak_change,
        format_func=lambda value: (
            "—"
            if value is None
            else f"{value} ({sample_to_time(int(value), fs):.2f} с)"
        ),
    )
    selected_peak = st.session_state.get(state.KEY_BLIND_SELECTED_PEAK)
    move_cols = st.columns(6)
    for column, delta, label in (
        (move_cols[0], -10, "−10"),
        (move_cols[1], -1, "−1"),
        (move_cols[2], 1, "+1"),
        (move_cols[3], 10, "+10"),
    ):
        if column.button(label, key=f"blind_move_{delta}"):
            if selected_peak is None:
                state.flash(
                    state.KEY_BLIND_FLASH,
                    "Сначала выберите пик для переноса.",
                )
            else:
                new_sample = int(selected_peak) + delta
                try:
                    session.move_peak(window_id, int(selected_peak), new_sample)
                except ValueError as exc:
                    state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
                else:
                    error = _save_draft(session)
                    state.flash(
                        state.KEY_BLIND_FLASH,
                        error
                        or f"Пик перенесён: {selected_peak} → {new_sample} "
                        f"({sample_to_time(new_sample, fs):.2f} с).",
                    )
                    st.session_state[state.KEY_BLIND_SELECTED_PEAK] = new_sample
            st.rerun()
    if move_cols[4].button("Удалить пик", key="blind_delete_peak"):
        if selected_peak is None:
            state.flash(state.KEY_BLIND_FLASH, "Сначала выберите пик.")
        else:
            try:
                session.delete_peak(window_id, int(selected_peak))
            except ValueError as exc:
                state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
            else:
                error = _save_draft(session)
                state.flash(
                    state.KEY_BLIND_FLASH,
                    error or f"Пик {selected_peak} удалён.",
                )
                st.session_state[state.KEY_BLIND_SELECTED_PEAK] = None
        st.rerun()
    if move_cols[5].button("Отменить действие", key="blind_undo"):
        try:
            session.undo(window_id)
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or "Последнее действие отменено.",
            )
            st.session_state[state.KEY_BLIND_SELECTED_PEAK] = None
        st.rerun()
    st.checkbox(
        "Перенести выбранный пик кликом по ЭКГ",
        key=state.KEY_BLIND_MOVE_MODE,
    )
    if st.session_state.get(state.KEY_BLIND_MOVE_MODE) and selected_peak is None:
        st.caption("Для переноса кликом сначала выберите пик.")
    add_cols = st.columns([2, 1])
    add_sample = add_cols[0].number_input(
        "Добавить пик (отсчёт)",
        min_value=0,
        max_value=max(0, n_samples - 1),
        value=0,
        step=1,
        key="blind_add_sample",
    )
    if add_cols[1].button("Добавить пик", key="blind_add_peak"):
        try:
            session.add_peak(window_id, int(add_sample))
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error
                or f"Добавлен пик {int(add_sample)} "
                f"({sample_to_time(int(add_sample), fs):.2f} с).",
            )
            st.session_state[state.KEY_BLIND_SELECTED_PEAK] = int(add_sample)
        st.rerun()
    if state.KEY_BLIND_NOTES not in st.session_state:
        st.session_state[state.KEY_BLIND_NOTES] = current.notes
    notes = st.text_area(
        "Заметки",
        key=state.KEY_BLIND_NOTES,
    )
    if notes != current.notes:
        current.notes = notes
        error = _save_draft(session)
        if error:
            state.flash(state.KEY_BLIND_FLASH, error)
            st.rerun()
    _render_unreadable_editor(session, window_id, fs, n_samples, notes)
    st.markdown("**Завершение окна**")
    finish_cols = st.columns(3)
    if finish_cols[0].button(
        "Завершить: проверено (есть пики)", key="blind_finish_completed"
    ):
        try:
            session.finish_window(window_id, status=STATUS_COMPLETED, notes=notes)
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or f"Окно {window_id} завершено: проверено, есть пики.",
            )
        st.rerun()
    if finish_cols[1].button(
        "Завершить: проверено, пиков нет", key="blind_finish_no_peaks"
    ):
        try:
            session.finish_window(
                window_id, status=STATUS_COMPLETED_NO_PEAKS, notes=notes
            )
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or f"Окно {window_id} завершено: проверено, пиков нет.",
            )
        st.rerun()
    if finish_cols[2].button(
        "Завершить: всё окно нечитаемо", key="blind_finish_unreadable"
    ):
        try:
            session.mark_unreadable(window_id, notes=notes)
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            error = _save_draft(session)
            state.flash(
                state.KEY_BLIND_FLASH,
                error or f"Окно {window_id} отмечено как полностью нечитаемое.",
            )
        st.rerun()
    if st.button("Сохранить черновик", key="blind_save_draft"):
        error = _save_draft(session)
        state.flash(
            state.KEY_BLIND_FLASH,
            error or f"Черновик сохранён: {session.labels_path}",
        )
        st.rerun()
    st.download_button(
        "Скачать labels.csv",
        data=_labels_csv_text(session),
        file_name=f"labels_{reviewer}.csv",
        mime="text/csv",
        key="blind_download",
    )


def _label_summary(label: Label | None) -> str:
    if label is None:
        return "нет метки"
    return (
        f"пиков {len(label.peaks)}, нечитаемых {len(label.unreadable)}, "
        f"action={label.action or '—'}, status={label.status or '—'}"
    )


def _render_agreement(
    windows: Mapping[str, Mapping[str, Any]],
    labels1_path: Path,
    labels2_path: Path,
    *,
    run_dir: Path,
) -> None:
    if not labels1_path.exists() or not labels2_path.exists():
        st.info(
            "Согласование станет доступно после завершения обоих проходов: "
            "нужны файлы меток обоих рецензентов."
        )
        return
    try:
        labels1 = load_labels(labels1_path, windows, allow_empty=True)
        labels2 = load_labels(labels2_path, windows, allow_empty=True)
    except (OSError, ValueError) as exc:
        st.warning(f"Не удалось прочитать метки для согласования: {exc}")
        return
    coverage1 = label_coverage(labels1, windows)
    coverage2 = label_coverage(labels2, windows)
    try:
        validate_complete_labels(labels1, windows)
        validate_complete_labels(labels2, windows)
    except ValueError:
        st.info(
            "Согласование станет доступно после завершения обоих проходов. "
            f"reviewer1: завершено {len(coverage1['finished'])} из "
            f"{len(windows)}; reviewer2: завершено "
            f"{len(coverage2['finished'])} из {len(windows)}."
        )
        return
    out_dir = run_dir
    resolved_path = out_dir / "labels_resolved.csv"
    discrepancies_path = out_dir / "discrepancies.json"
    status_path = out_dir / "resolution_status.json"
    history_path = out_dir / "resolution_history.jsonl"
    if not resolved_path.exists():
        try:
            result = resolve_reviewers(
                windows,
                labels1_path,
                labels2_path,
                out_dir,
                peak_tolerance_samples=2,
            )
        except (OSError, ValueError) as exc:
            st.error(f"Не удалось сформировать согласование: {exc}")
            return
        state.flash(
            state.KEY_BLIND_AGREEMENT_FLASH,
            "Согласование инициализировано: "
            f"согласовано {result['counts']['agreed']}, "
            f"расхождений {result['counts']['disputed']}.",
        )
    flash_message = state.pop_flash(state.KEY_BLIND_AGREEMENT_FLASH)
    if flash_message:
        st.info(flash_message)

    # Комплект согласования проверяется до показа статуса и «успеха»:
    # повреждённый или неполный файл — понятная ошибка, а не ложное
    # «расхождений нет» и не traceback.
    try:
        load_labels(resolved_path, windows, allow_empty=True)
    except (OSError, ValueError) as exc:
        st.error(f"Файл согласования labels_resolved.csv повреждён: {exc}")
        return
    if not discrepancies_path.exists():
        st.error("Комплект согласования неполный: нет файла discrepancies.json.")
        return
    try:
        payload = json.loads(discrepancies_path.read_text())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Файл расхождений discrepancies.json повреждён: {exc}")
        return
    if not isinstance(payload, list):
        st.error("Файл расхождений discrepancies.json должен содержать список.")
        return
    if any(not isinstance(item, dict) or not item.get("window_id") for item in payload):
        st.error("Файл расхождений discrepancies.json содержит некорректные записи.")
        return
    disputed: list[dict[str, Any]] = [dict(item) for item in payload]
    if not status_path.exists():
        st.error("Комплект согласования неполный: нет файла resolution_status.json.")
        return
    try:
        loaded = json.loads(status_path.read_text())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Файл статуса согласования resolution_status.json повреждён: {exc}")
        return
    if not isinstance(loaded, dict):
        st.error(
            "Файл статуса согласования resolution_status.json должен содержать "
            "JSON-объект."
        )
        return
    status_payload: dict[str, Any] = loaded
    if not history_path.exists():
        st.error("Комплект согласования неполный: нет файла resolution_history.jsonl.")
        return
    try:
        history = load_resolution_history(history_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Файл истории согласования resolution_history.jsonl повреждён: {exc}")
        return
    if any(not isinstance(entry, dict) for entry in history):
        st.error(
            "Файл истории согласования resolution_history.jsonl содержит "
            "некорректные записи."
        )
        return
    disputed_ids = sorted(str(item.get("window_id")) for item in disputed)
    status_disputed = status_payload.get("disputed_windows")
    if isinstance(status_disputed, list):
        status_ids = sorted(str(item) for item in status_disputed)
        if status_ids != disputed_ids:
            st.error(
                "Файлы согласования не согласованы: discrepancies.json и "
                "resolution_status.json содержат разные списки спорных окон."
            )
            return
    if status_payload.get("status") == "есть расхождения" and not disputed:
        st.error(
            "Файлы согласования не согласованы: статус «есть расхождения», "
            "но discrepancies.json пуст."
        )
        return
    counts = status_payload.get("counts", {})
    if not isinstance(counts, dict):
        counts = {}
    st.markdown(
        f"**Статус согласования:** {status_payload.get('status', '—')} · "
        f"всего {counts.get('total', len(windows))}, согласовано "
        f"{counts.get('resolved', 0)}, расхождений "
        f"{counts.get('disputed', len(disputed))}, пропущено "
        f"{counts.get('missing', 0)}."
    )
    if disputed:
        rows = []
        for item in disputed:
            window_id = str(item.get("window_id"))
            reasons = item.get("reasons") or []
            if not isinstance(reasons, (list, tuple)):
                reasons = [str(reasons)]
            rows.append(
                {
                    "окно": window_id,
                    "причины": ", ".join(str(reason) for reason in reasons),
                    "reviewer1": _label_summary(labels1.get(window_id)),
                    "reviewer2": _label_summary(labels2.get(window_id)),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
        window_ids = [str(item.get("window_id")) for item in disputed]
        if st.session_state.get("blind_dispute_window") not in window_ids:
            st.session_state["blind_dispute_window"] = window_ids[0]
        selected_window = st.selectbox(
            "Спорное окно",
            window_ids,
            key="blind_dispute_window",
        )
        item = next(
            entry
            for entry in disputed
            if str(entry.get("window_id")) == selected_window
        )
        label1 = labels1.get(selected_window)
        label2 = labels2.get(selected_window)
        cols = st.columns(2)
        with cols[0]:
            st.markdown("**reviewer1**")
            if label1 is not None:
                st.write(
                    f"пики: {list(label1.peaks)}; нечитаемые: "
                    f"{list(label1.unreadable)}; action={label1.action}; "
                    f"status={label1.status}; notes={label1.notes!r}"
                )
        with cols[1]:
            st.markdown("**reviewer2**")
            if label2 is not None:
                st.write(
                    f"пики: {list(label2.peaks)}; нечитаемые: "
                    f"{list(label2.unreadable)}; action={label2.action}; "
                    f"status={label2.status}; notes={label2.notes!r}"
                )
        st.caption(
            "Ручное разрешение выполняет человек. Укажите, кто разрешил "
            "(resolved_by, не agreement/auto), и заметку."
        )
        choice = st.radio(
            "Взять метку",
            ["reviewer1", "reviewer2"],
            key="blind_resolution_choice",
            horizontal=True,
        )
        resolved_by = st.text_input(
            "resolved_by (кто разрешил)", key="blind_resolved_by"
        )
        note = st.text_input("Заметка", key="blind_resolution_note")
        if st.button("Сохранить ручное разрешение", key="blind_resolve_button"):
            chosen = label1 if choice == "reviewer1" else label2
            if chosen is None:
                st.error("У выбранного рецензента нет метки для этого окна.")
            elif not resolved_by.strip() or resolved_by.strip().lower() in (
                "agreement",
                "auto",
            ):
                st.error(
                    "Укажите resolved_by: имя человека, который разрешил "
                    "расхождение (не agreement/auto)."
                )
            else:
                try:
                    record_resolution(
                        out_dir,
                        selected_window,
                        chosen,
                        windows=windows,
                        resolved_by=resolved_by.strip(),
                        note=note,
                    )
                except (OSError, ValueError) as exc:
                    st.error(f"Не удалось сохранить разрешение: {exc}")
                else:
                    state.flash(
                        state.KEY_BLIND_AGREEMENT_FLASH,
                        f"Окно {selected_window} разрешено вручную: "
                        f"resolved_by={resolved_by.strip()}.",
                    )
                    st.rerun()
    else:
        st.success("Расхождений нет; labels_resolved.csv готов.")
    if history:
        st.markdown("**История согласования**")
        history_rows = []
        for entry in history:
            reasons = entry.get("reasons") or []
            if not isinstance(reasons, (list, tuple)):
                reasons = [str(reasons)]
            history_rows.append(
                {
                    "время": entry.get("timestamp"),
                    "окно": entry.get("window_id"),
                    "событие": entry.get("event"),
                    "resolved_by": entry.get("resolved_by"),
                    "заметка": entry.get("note"),
                    "причины": ", ".join(str(reason) for reason in reasons),
                }
            )
        st.dataframe(history_rows, hide_index=True, width="stretch")


def render(
    run_dir: Path | None = None,
    *,
    reviewer: str | None = None,
    allow_agreement: bool = True,
    allow_reviewer_switch: bool = True,
) -> None:
    """Отрисовывает режим «Слепая разметка».

    Для роли рецензента передаются фиксированные ``reviewer`` и
    ``allow_agreement=False``, ``allow_reviewer_switch=False``: чужие метки,
    переключатель профиля и раздел согласования недоступны.
    """
    st.title("Слепая разметка")
    run_dir_path = (
        Path(run_dir) if run_dir is not None else data_access.resolve_run_dir()
    )
    try:
        windows = data_access.load_blind_windows(run_dir_path)
        signals = data_access.load_blind_signals(run_dir_path)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))
        return
    if not windows:
        st.warning("В слепом наборе нет окон.")
        return
    if allow_reviewer_switch:
        state.ensure(state.KEY_BLIND_REVIEWER, reviewer or "reviewer1")
        reviewer = st.selectbox(
            "Рецензент",
            ["reviewer1", "reviewer2"],
            key=state.KEY_BLIND_REVIEWER,
        )
    else:
        if reviewer is None:
            reviewer = st.session_state.get(state.KEY_BLIND_REVIEWER, "reviewer1")
        st.session_state[state.KEY_BLIND_REVIEWER] = reviewer
        st.caption(f"Рецензент: {reviewer}")
    labels_path = data_access.reviewers_dir(run_dir_path) / reviewer / "labels.csv"
    session, error = _get_session(reviewer, windows, labels_path, run_dir=run_dir_path)
    if error or session is None:
        st.error(error or "Не удалось открыть сессию разметки.")
        return
    progress = session.progress()
    st.progress(progress["finished"] / progress["total"] if progress["total"] else 0.0)
    cols = st.columns(5)
    cols[0].metric("Всего окон", progress["total"])
    cols[1].metric("Завершено", progress["finished"])
    cols[2].metric("Незавершённых", progress["unfinished"])
    cols[3].metric("Без пиков", progress["by_status"].get(STATUS_COMPLETED_NO_PEAKS, 0))
    cols[4].metric("Нечитаемых", progress["by_status"].get(STATUS_UNREADABLE, 0))
    if allow_agreement:
        st.caption(
            "Дополнительные каналы и ключ соответствия в этом режиме недоступны. "
            "Два рецензента работают независимо; согласование — после "
            "завершения обоих проходов."
        )
    else:
        st.caption(
            "Доступны только ваши отметки и слепые окна; другие профили и "
            "подсказки алгоритма недоступны."
        )
    if st.checkbox("Показать инструкцию рецензенту", key="blind_show_instruction"):
        st.markdown(data_access.load_blind_instruction(run_dir_path))
    labels_all = session.labels(include_unfinished=True)
    status_by_id = {
        wid: labels_all[wid].status if wid in labels_all else STATUS_UNFINISHED
        for wid in session.window_ids
    }
    nav_cols = st.columns([1, 1, 4])
    if nav_cols[0].button("← Предыдущее", key="blind_prev_window"):
        try:
            session.previous_window()
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            st.session_state[state.KEY_BLIND_WINDOW] = session.current_window_id
            _reset_window_widgets()
            st.session_state[state.KEY_BLIND_NOTES] = session.current_state.notes
        st.rerun()
    if nav_cols[1].button("Следующее →", key="blind_next_window"):
        try:
            session.next_window()
        except ValueError as exc:
            state.flash(state.KEY_BLIND_FLASH, f"Ошибка: {exc}")
        else:
            st.session_state[state.KEY_BLIND_WINDOW] = session.current_window_id
            _reset_window_widgets()
            st.session_state[state.KEY_BLIND_NOTES] = session.current_state.notes
        st.rerun()
    if st.session_state.get(state.KEY_BLIND_WINDOW) not in session.window_ids:
        st.session_state[state.KEY_BLIND_WINDOW] = session.current_window_id
    selected_window = nav_cols[2].selectbox(
        "Окно",
        session.window_ids,
        key=state.KEY_BLIND_WINDOW,
        format_func=lambda wid: (
            f"{wid} — {_status_ru(status_by_id.get(wid, STATUS_UNFINISHED))}"
        ),
    )
    if selected_window != session.current_window_id:
        session.go_to(selected_window)
        _reset_window_widgets()
        st.session_state[state.KEY_BLIND_NOTES] = session.current_state.notes
    window_id = session.current_window_id
    current = session.current_state
    signal = signals.get(window_id, {}).get("ecg")
    if signal is None:
        st.error(f"Нет ЭКГ для окна {window_id}.")
        return
    ecg = np.asarray(signal, dtype=float)
    if len(ecg) != current.n_samples:
        st.warning(
            f"Длина ЭКГ ({len(ecg)}) не совпадает с ожидаемой "
            f"({current.n_samples}); используйте доступный сигнал."
        )
    flash_message = state.pop_flash(state.KEY_BLIND_FLASH)
    if flash_message:
        st.info(flash_message)
    _render_editor(
        session,
        window_id,
        ecg,
        current.fs,
        current.n_samples,
        reviewer,
    )
    if not allow_agreement:
        return
    st.divider()
    st.subheader("Согласование")
    if not session.is_complete():
        st.info(
            "Согласование станет доступно после завершения обоих проходов. "
            f"Текущий рецензент завершил {progress['finished']} из "
            f"{progress['total']} окон."
        )
        return
    labels1_path = data_access.reviewers_dir(run_dir_path) / "reviewer1" / "labels.csv"
    labels2_path = data_access.reviewers_dir(run_dir_path) / "reviewer2" / "labels.csv"
    _render_agreement(windows, labels1_path, labels2_path, run_dir=run_dir_path)
