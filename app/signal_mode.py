"""Три вкладки разбора сигнала. Окно записи и учебные примеры независимы."""

import streamlit as st

from app import components, data_access, explanations, signal_view, state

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
    status = data_access.frozen_config_status()
    config = status["config"]
    st.markdown(_COMPACT_STYLE, unsafe_allow_html=True)
    st.title("Разбор сигнала")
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
    for tab, example, selected_key, chart_key in (
        (tab1, "deleted_peak", state.KEY_SIGNAL_EXAMPLE1_RR, "signal_example1_chart"),
        (tab2, "three_pulses", state.KEY_SIGNAL_EXAMPLE2_RR, "signal_example2_chart"),
    ):
        with tab:
            spec = data_access.find_record(f"synthetic:{example}")
            if spec is None:
                st.error("Синтетический пример недоступен.")
                continue
            signal_view.render_example_tab(
                spec,
                config,
                example_id=example,
                selected_key=selected_key,
                chart_key=chart_key,
            )
    with tab3:
        signal_view.render_record_tab(config)
