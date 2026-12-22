"""Режим «Разбор сигнала»: вкладки примеров и записи поверх app.signal_view.

Здесь остаётся только оболочка Streamlit: значения по умолчанию, синхронизация
выбранной записи и три вкладки. Настройки, переходы и общий разбор RR живут в
``app.signal_view``, пояснения — в ``app.explanations``.
"""

from __future__ import annotations

from typing import Any, Mapping

import streamlit as st

from app import components, data_access, explanations, signal_view, state

_CHART_KEYS = (
    "signal_chart",
    "signal_example1_chart",
    "signal_example2_chart",
)


def _config() -> dict[str, Any]:
    return data_access.working_config()


def _init_defaults(config: Mapping[str, Any]) -> None:
    defaults = signal_view.default_signal_settings(config)
    state.ensure(state.KEY_SIGNAL_GROUP, defaults.group)
    state.ensure(state.KEY_SIGNAL_SEGMENT, defaults.segment)
    state.ensure(state.KEY_SIGNAL_START, defaults.start_s)
    state.ensure(state.KEY_SIGNAL_END, defaults.end_s)
    state.ensure(state.KEY_SIGNAL_DETECTOR, defaults.detector)
    state.ensure(state.KEY_SIGNAL_MODE, defaults.mode)
    state.ensure(state.KEY_SIGNAL_THRESHOLD, defaults.threshold)
    state.ensure(state.KEY_SIGNAL_NOISE_KIND, defaults.noise_kind)
    state.ensure(state.KEY_SIGNAL_NOISE_VARIANT, defaults.noise_variant)
    state.ensure(state.KEY_SIGNAL_NOISE_CHANNEL, defaults.noise_channel)
    state.ensure(state.KEY_SIGNAL_NOISE_LEVEL, defaults.noise_level)
    state.ensure(state.KEY_SIGNAL_SEED, defaults.seed)
    state.ensure(state.KEY_SIGNAL_SELECTED_RR, defaults.selected_rr)
    state.ensure(state.KEY_SIGNAL_SHOW_OTHER, defaults.show_other)
    state.ensure(state.KEY_SIGNAL_SHOW_ORIGINAL, defaults.show_original)
    state.ensure(state.KEY_SIGNAL_SHOW_PPG, defaults.show_ppg)
    state.ensure(state.KEY_SIGNAL_EXAMPLE1_RR, None)
    state.ensure(state.KEY_SIGNAL_EXAMPLE2_RR, 0)
    state.ensure(state.KEY_SIGNAL_CONTROL_CASE, defaults.control_case)
    state.ensure(state.KEY_SIGNAL_LAST_GROUP, None)
    state.ensure(state.KEY_SIGNAL_LAST_SEGMENT, None)
    state.ensure(state.KEY_SIGNAL_LAST_SETTINGS, None)
    state.ensure(state.KEY_SIGNAL_LAST_WINDOW, {})
    state.ensure(state.KEY_SIGNAL_FLASH, None)


def _sync_selection(config: Mapping[str, Any]) -> data_access.RecordSpec:
    groups = data_access.list_record_groups()
    group_ids = [group.id for group in groups]
    group_id = str(st.session_state.get(state.KEY_SIGNAL_GROUP, ""))
    if group_id not in group_ids:
        group_id = group_ids[0] if group_ids else ""
        st.session_state[state.KEY_SIGNAL_GROUP] = group_id
    group = next((g for g in groups if g.id == group_id), None)
    if group is None:
        raise ValueError("Нет доступных записей или примеров.")
    segment_ids = [spec.id for spec in group.segments]
    segment_id = str(st.session_state.get(state.KEY_SIGNAL_SEGMENT, ""))
    if segment_id not in segment_ids:
        segment_id = segment_ids[0]
        st.session_state[state.KEY_SIGNAL_SEGMENT] = segment_id
    spec = next(s for s in group.segments if s.id == segment_id)
    last_group = st.session_state.get(state.KEY_SIGNAL_LAST_GROUP)
    last_segment = st.session_state.get(state.KEY_SIGNAL_LAST_SEGMENT)
    if last_group != group_id or last_segment != segment_id:
        st.session_state[state.KEY_SIGNAL_START] = float(spec.default_start_s)
        st.session_state[state.KEY_SIGNAL_END] = float(spec.default_end_s)
        st.session_state[state.KEY_SIGNAL_SELECTED_RR] = None
        st.session_state[state.KEY_SIGNAL_CONTROL_CASE] = None
        st.session_state[state.KEY_SIGNAL_LAST_GROUP] = group_id
        st.session_state[state.KEY_SIGNAL_LAST_SEGMENT] = segment_id
        # Сбрасываем окно только у графика записи: окна вкладок примеров
        # не должны терять выбранный RR при смене записи или сегмента.
        windows = st.session_state.get(state.KEY_SIGNAL_LAST_WINDOW)
        if isinstance(windows, Mapping):
            remaining = {k: v for k, v in windows.items() if k != "signal_chart"}
        else:
            remaining = {}
        st.session_state[state.KEY_SIGNAL_LAST_WINDOW] = remaining
        for chart_key in _CHART_KEYS:
            components.clear_rr_selection(chart_key)
    return spec


def _render_example(
    spec: data_access.RecordSpec,
    config: Mapping[str, Any],
    *,
    example_id: str,
    selected_key: str,
    chart_key: str,
    default_selected: int | None = None,
) -> None:
    signal_view.render_example_tab(
        spec,
        config,
        example_id=example_id,
        selected_key=selected_key,
        chart_key=chart_key,
        default_selected=default_selected,
    )


def _render_settings_and_record(config: Mapping[str, Any]) -> None:
    signal_view.render_record_tab(config)


_COMPACT_STYLE = """
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 4rem;
    padding-bottom: 4rem;
}
[data-testid="stMainBlockContainer"] h1 {
    padding: 0 0 0.25rem;
    font-size: 2rem;
    line-height: 1.2;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
[data-testid="stMainBlockContainer"] [data-testid="stTab"] {
    padding-top: 0.25rem;
    padding-bottom: 0.25rem;
}
</style>
"""


def _render_top_hint() -> None:
    """Короткая подсказка и определения трёх решений над вкладками."""
    parts = []
    for label, badge, definition in explanations.decision_definitions():
        color = components.DECISION_COLORS.get(label, "#616161")
        parts.append(
            f'<span style="color:{color}"><b>{badge}</b></span> — {definition}'
        )
    st.markdown(
        f"{explanations.TOP_HINT}  \n"
        f'<span style="font-size:0.85em">{" · ".join(parts)}</span>',
        unsafe_allow_html=True,
    )


def render() -> None:
    """Отрисовывает режим «Разбор сигнала»."""
    config = _config()
    _init_defaults(config)
    if data_access.list_record_groups():
        _sync_selection(config)
    st.markdown(_COMPACT_STYLE, unsafe_allow_html=True)
    st.title("Разбор сигнала")
    status = data_access.frozen_config_status()
    if not status.get("ok"):
        source = status.get("source") or "встроенные значения"
        st.warning(
            "Рабочая конфигурация не прошла проверку: "
            f"{status.get('reason')}. Демонстрационные настройки взяты из "
            f"{source}; это не зафиксированная рабочая конфигурация. "
            "Итоговая оценка по реальным меткам отключена."
        )
    _render_top_hint()
    tab1, tab2, tab3 = st.tabs(
        [
            "Пример: пропуск пика 800→1600 мс",
            "Пример: 600→1200 мс (проверка)",
            "Запись и настройки",
        ]
    )
    with tab1:
        spec = data_access.find_record("synthetic:deleted_peak")
        if spec is None:
            st.error("Синтетический пример 800→1600 мс недоступен.")
        else:
            _render_example(
                spec,
                config,
                example_id="deleted_peak",
                selected_key=state.KEY_SIGNAL_EXAMPLE1_RR,
                chart_key="signal_example1_chart",
            )
    with tab2:
        spec = data_access.find_record("synthetic:three_pulses")
        if spec is None:
            st.error("Синтетический пример 600→1200 мс недоступен.")
        else:
            _render_example(
                spec,
                config,
                example_id="three_pulses",
                selected_key=state.KEY_SIGNAL_EXAMPLE2_RR,
                chart_key="signal_example2_chart",
            )
    with tab3:
        _render_settings_and_record(config)
