"""Настройки, переходы и общий компонент разбора RR для всех вкладок.

Модуль собирает в одном месте то, что раньше было размазано по
``signal_mode.py``: значения по умолчанию и сброс настроек, параметры
обычного и свободного расчёта, ключ окна для графика, сообщения о переходах
и разбор выбранной пары RR. Вкладки примеров и записи используют один и тот
же ``render_rr_analysis``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import streamlit as st

from app import analysis, components, data_access, explanations, state
from vkr.interval_rejection import rejection_params


def _last_settings_key() -> str:
    return state.KEY_SIGNAL_LAST_SETTINGS


def _last_window_key() -> str:
    return state.KEY_SIGNAL_LAST_WINDOW


@dataclass(frozen=True)
class SignalSettings:
    """Все настройки вкладки записи в одном снимке."""

    group: str
    segment: str
    start_s: float
    end_s: float
    detector: str
    mode: str
    threshold: float
    noise_kind: str
    noise_variant: str
    noise_channel: str
    noise_level: float
    seed: int
    show_other: bool
    show_original: bool
    show_ppg: bool
    selected_rr: int | None
    control_case: str | None


@dataclass(frozen=True)
class Transition:
    """Короткое сообщение о переходе и что при нём сбросить."""

    kind: str
    message: str
    reset_control_case: bool
    reset_selection: bool


def default_signal_settings(config: Mapping[str, Any]) -> SignalSettings:
    """Единственный источник значений по умолчанию и сброса настроек."""
    groups = data_access.list_record_groups()
    default_group = groups[0] if groups else None
    default_spec = default_group.segments[0] if default_group else None
    return SignalSettings(
        group=default_group.id if default_group else "",
        segment=default_spec.id if default_spec else "",
        start_s=float(default_spec.default_start_s) if default_spec else 0.0,
        end_s=float(default_spec.default_end_s) if default_spec else 30.0,
        detector=data_access.default_detector(config),
        mode="v2_ecg",
        threshold=float(data_access.default_threshold(config, "v2_ecg")),
        noise_kind="none",
        noise_variant="control",
        noise_channel="ecg",
        noise_level=0.25,
        seed=int(config.get("seed", 20261219)),
        show_other=False,
        show_original=True,
        show_ppg=True,
        selected_rr=None,
        control_case=None,
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except TypeError, ValueError:
        return None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def settings_from_state() -> SignalSettings:
    """Снимок настроек из session_state (после отрисовки виджетов)."""
    return SignalSettings(
        group=str(st.session_state.get(state.KEY_SIGNAL_GROUP, "")),
        segment=str(st.session_state.get(state.KEY_SIGNAL_SEGMENT, "")),
        start_s=float(st.session_state.get(state.KEY_SIGNAL_START, 0.0)),
        end_s=float(st.session_state.get(state.KEY_SIGNAL_END, 30.0)),
        detector=str(st.session_state.get(state.KEY_SIGNAL_DETECTOR, "neurokit")),
        mode=str(st.session_state.get(state.KEY_SIGNAL_MODE, "v2_ecg")),
        threshold=float(st.session_state.get(state.KEY_SIGNAL_THRESHOLD, 0.6)),
        noise_kind=str(st.session_state.get(state.KEY_SIGNAL_NOISE_KIND, "none")),
        noise_variant=str(
            st.session_state.get(state.KEY_SIGNAL_NOISE_VARIANT, "control")
        ),
        noise_channel=str(st.session_state.get(state.KEY_SIGNAL_NOISE_CHANNEL, "ecg")),
        noise_level=float(st.session_state.get(state.KEY_SIGNAL_NOISE_LEVEL, 0.25)),
        seed=int(st.session_state.get(state.KEY_SIGNAL_SEED, 20261219)),
        show_other=bool(st.session_state.get(state.KEY_SIGNAL_SHOW_OTHER, False)),
        show_original=bool(st.session_state.get(state.KEY_SIGNAL_SHOW_ORIGINAL, True)),
        show_ppg=bool(st.session_state.get(state.KEY_SIGNAL_SHOW_PPG, True)),
        selected_rr=_optional_int(st.session_state.get(state.KEY_SIGNAL_SELECTED_RR)),
        control_case=_optional_str(st.session_state.get(state.KEY_SIGNAL_CONTROL_CASE)),
    )


def apply_settings(settings: SignalSettings) -> None:
    """Записать снимок настроек в session_state (сброс и быстрые переходы)."""
    st.session_state[state.KEY_SIGNAL_GROUP] = settings.group
    st.session_state[state.KEY_SIGNAL_SEGMENT] = settings.segment
    st.session_state[state.KEY_SIGNAL_START] = float(settings.start_s)
    st.session_state[state.KEY_SIGNAL_END] = float(settings.end_s)
    st.session_state[state.KEY_SIGNAL_DETECTOR] = settings.detector
    st.session_state[state.KEY_SIGNAL_MODE] = settings.mode
    st.session_state[state.KEY_SIGNAL_THRESHOLD] = float(settings.threshold)
    st.session_state[state.KEY_SIGNAL_NOISE_KIND] = settings.noise_kind
    st.session_state[state.KEY_SIGNAL_NOISE_VARIANT] = settings.noise_variant
    st.session_state[state.KEY_SIGNAL_NOISE_CHANNEL] = settings.noise_channel
    st.session_state[state.KEY_SIGNAL_NOISE_LEVEL] = float(settings.noise_level)
    st.session_state[state.KEY_SIGNAL_SEED] = int(settings.seed)
    st.session_state[state.KEY_SIGNAL_SHOW_OTHER] = bool(settings.show_other)
    st.session_state[state.KEY_SIGNAL_SHOW_ORIGINAL] = bool(settings.show_original)
    st.session_state[state.KEY_SIGNAL_SHOW_PPG] = bool(settings.show_ppg)
    st.session_state[state.KEY_SIGNAL_SELECTED_RR] = settings.selected_rr
    st.session_state[state.KEY_SIGNAL_CONTROL_CASE] = settings.control_case


def compute_kwargs(
    settings: SignalSettings,
    *,
    control_case: str | None = None,
    use_passed_peaks: bool = False,
) -> dict[str, Any]:
    """Параметры ``data_access.compute_signal_state`` для обычного и свободного расчёта.

    ``config`` сюда не входит и передаётся отдельно:
    ``compute_signal_state(spec, config=config, **compute_kwargs(...))``.
    Обычный и свободный расчёт отличаются только ``control_case``.
    """
    return {
        "start_s": float(settings.start_s),
        "end_s": float(settings.end_s),
        "detector": settings.detector,
        "mode": settings.mode,
        "threshold": float(settings.threshold),
        "noise_kind": settings.noise_kind,
        "noise_variant": settings.noise_variant,
        "noise_channel": settings.noise_channel,
        "noise_level": float(settings.noise_level),
        "seed": int(settings.seed),
        "use_passed_peaks": bool(use_passed_peaks),
        "control_case": control_case,
    }


def _noise_signature(signal_state: data_access.SignalState) -> tuple[Any, ...]:
    """Подпись применённой помехи: ``noise_key`` сам по себе её не содержит."""
    return tuple(
        (
            item.get("kind"),
            item.get("variant"),
            item.get("channel"),
            item.get("start"),
            item.get("stop"),
            item.get("seed"),
            item.get("snr_db"),
        )
        for item in signal_state.details
    )


def figure_key(signal_state: data_access.SignalState) -> tuple[Any, ...]:
    """Ключ окна графика без выбранного RR.

    Меняется при смене записи/сегмента, границ окна, детектора, помехи или
    длины списка видимых RR. Смена выбранного RR ключ не меняет.
    """
    return (
        signal_state.spec.id,
        int(signal_state.vis_start),
        int(signal_state.vis_end),
        str(signal_state.detector),
        str(signal_state.noise_key),
        _noise_signature(signal_state),
        len(signal_state.visible_records),
    )


def _float_changed(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) > 1e-9


def _transition(
    kind: str, *, reset_control_case: bool, reset_selection: bool
) -> Transition:
    return Transition(
        kind=kind,
        message=explanations.explain_transition(kind),
        reset_control_case=reset_control_case,
        reset_selection=reset_selection,
    )


def detect_transition(
    previous: SignalSettings | None, current: SignalSettings
) -> Transition | None:
    """Что изменилось между двумя снимками настроек и что сбросить.

    Смена записи/сегмента/границ/детектора/помехи сбрасывает контрольный
    случай и выбранную пару. Смена только режима или порога сохраняет поток
    пиков и выбранную пару. Смена только отображения или выбранного RR
    перехода не создаёт.
    """
    if previous is None:
        return None
    if previous.group != current.group:
        return _transition("group", reset_control_case=True, reset_selection=True)
    if previous.segment != current.segment:
        return _transition("segment", reset_control_case=True, reset_selection=True)
    if _float_changed(previous.start_s, current.start_s) or _float_changed(
        previous.end_s, current.end_s
    ):
        return _transition("bounds", reset_control_case=True, reset_selection=True)
    if previous.detector != current.detector:
        return _transition("detector", reset_control_case=True, reset_selection=True)
    if (
        previous.noise_kind != current.noise_kind
        or previous.noise_variant != current.noise_variant
        or previous.noise_channel != current.noise_channel
        or _float_changed(previous.noise_level, current.noise_level)
        or int(previous.seed) != int(current.seed)
    ):
        return _transition("noise", reset_control_case=True, reset_selection=True)
    if previous.mode != current.mode:
        return _transition("mode", reset_control_case=False, reset_selection=False)
    if _float_changed(previous.threshold, current.threshold):
        return _transition("threshold", reset_control_case=False, reset_selection=False)
    return None


def _clamp_index(value: Any, count: int) -> int:
    try:
        index = int(value)
    except TypeError, ValueError:
        index = 0
    if index < 0:
        return 0
    if index >= count:
        return count - 1
    return index


def _ensure_signal_defaults(config: Mapping[str, Any]) -> None:
    defaults = default_signal_settings(config)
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
    state.ensure(state.KEY_SIGNAL_SHOW_OTHER, defaults.show_other)
    state.ensure(state.KEY_SIGNAL_SHOW_ORIGINAL, defaults.show_original)
    state.ensure(state.KEY_SIGNAL_SHOW_PPG, defaults.show_ppg)
    state.ensure(state.KEY_SIGNAL_SELECTED_RR, defaults.selected_rr)
    state.ensure(state.KEY_SIGNAL_CONTROL_CASE, defaults.control_case)


def _render_decision_card(
    title: str,
    decision: explanations.V1Explanation | explanations.V2Explanation | None,
    *,
    threshold: float,
    missing_text: str | None,
) -> None:
    if decision is None:
        st.markdown(f"**{title}**")
        st.write(missing_text or "нет соответствующей пары")
        return
    st.markdown(
        f"**{title}** · **{explanations.decision_badge(decision.label)}** · "
        f"порог {explanations.format_threshold(threshold)}"
    )
    grounds = decision.grounds[:2]
    if grounds:
        st.markdown("  \n".join(grounds))


def _render_decision_cards(pair: explanations.PairExplanation, mode: str) -> None:
    canonical = "v2_auto" if mode == "v2" else mode
    if canonical in ("v2_ppg", "v2_auto"):
        mode_label = explanations.MODE_LABELS[canonical]
        ppg_headline = pair.ppg.headline if pair.ppg is not None else ""
        st.markdown(f"**{mode_label}:** {pair.label_text} · {ppg_headline}")
    elif canonical == "no_rejection":
        st.markdown("Без браковки: все валидные пары проходят; порог отключён.")
    _render_decision_card(
        "v1 · По двум пикам",
        pair.v1,
        threshold=pair.v1_threshold,
        missing_text=pair.v1_missing_text,
    )
    _render_decision_card(
        "v2 · По всему интервалу",
        pair.v2,
        threshold=pair.v2_threshold,
        missing_text=pair.v2_missing_text,
    )


def _render_origin_expander(
    pair: explanations.PairExplanation,
    *,
    threshold: float,
    accept_threshold: float,
    reject_threshold: float,
) -> None:
    with st.expander("Как получено решение", expanded=False):
        st.markdown(pair.origin_text)
        st.markdown(f"**{pair.mode.label}:** {pair.mode.headline}")
        for ground in pair.grounds:
            st.write(ground)
        if pair.v1 is not None:
            st.markdown(f"**v1:** {pair.v1.headline}")
            for ground in pair.v1.grounds:
                st.write(ground)
        if pair.v2 is not None:
            st.markdown(f"**v2:** {pair.v2.headline}")
            for ground in pair.v2.grounds:
                st.write(ground)
        st.caption(
            "Порядок порогов: сначала порог отклонения "
            f"{explanations.format_threshold(reject_threshold)}, затем порог "
            f"принятия {explanations.format_threshold(accept_threshold)}. "
            f"Активный порог: {explanations.format_threshold(threshold)}; "
            f"v1: {explanations.format_threshold(pair.v1_threshold)}; "
            f"v2: {explanations.format_threshold(pair.v2_threshold)}."
        )


def _render_features_expander(
    record: Any,
    signal_state: data_access.SignalState,
    *,
    selected: int,
) -> None:
    with st.expander("Признаки и коды причин", expanded=False):
        components.render_rr_detail(
            record,
            signal_state.fs,
            signal_state.load_start,
            index=selected,
        )
        codes = ", ".join(record.reasons) or "—"
        reason_lines = "; ".join(
            f"{code} — {explanations.reason_text(code)}" for code in record.reasons
        )
        st.markdown(
            f"Коды причин: `{codes}`" + (f" ({reason_lines})" if reason_lines else "")
        )
        features = record.features
        extra = features.extra if features is not None else {}
        candidate_sample = extra.get("internal_candidate_sample") if extra else None
        if candidate_sample is not None:
            abs_sample = signal_state.load_start + int(candidate_sample)
            st.markdown(
                f"Внутренний кандидат: {abs_sample} "
                f"({abs_sample / signal_state.fs:.2f} с, score "
                f"{explanations.format_score(extra.get('internal_candidate_score'))})."
            )


def render_rr_analysis(
    signal_state: data_access.SignalState,
    *,
    key: str,
    selected_key: str,
    mode: str,
    threshold: float,
    accept_threshold: float,
    reject_threshold: float,
    legacy_threshold: float,
    condition: str | None = None,
    default_selected: int | None = None,
    show_original: bool = True,
    show_other: bool = False,
    show_ppg: bool = True,
    show_metrics: bool = True,
    show_comparison: bool = True,
    show_table: bool = True,
) -> int | None:
    """Общий разбор выбранной пары RR для вкладок примеров и записи.

    Возвращает 0-based индекс выбранной пары или ``None``, если на видимом
    участке нет RR-интервалов.
    """
    if condition:
        st.markdown(condition)
    for message in signal_state.messages:
        st.warning(message)
    records = signal_state.visible_records
    if not records:
        st.info("RR-интервалов на видимом участке нет.")
        return None

    chart_key = key
    select_key = f"{key}_rr_select"
    rendered_key = f"{key}_rr_select_rendered"
    fk = figure_key(signal_state)

    # Пользователь сменил список RR: запоминаем выбор и перерисовываем.
    widget_value = st.session_state.get(select_key)
    rendered_value = st.session_state.get(rendered_key)
    if widget_value is not None and rendered_value is not None:
        try:
            changed = int(widget_value) != int(rendered_value)
        except TypeError, ValueError:
            changed = False
        if changed:
            new_selected = _clamp_index(widget_value, len(records))
            st.session_state[selected_key] = new_selected
            st.session_state[rendered_key] = new_selected
            components.clear_rr_selection(chart_key)
            st.rerun()

    selected = st.session_state.get(selected_key)
    if selected is None:
        selected = default_selected if default_selected is not None else 0
    selected = _clamp_index(selected, len(records))

    # Новое окно не наследует индекс от старого. Ключи окон храним словарём
    # по chart_key: вкладки рендерятся в одном прогоне и не должны затирать
    # окно друг друга.
    window_key = _last_window_key()
    windows = st.session_state.get(window_key)
    if not isinstance(windows, Mapping):
        windows = {}
    if windows.get(chart_key) != fk:
        selected = _clamp_index(
            default_selected if default_selected is not None else 0, len(records)
        )
        components.clear_rr_selection(chart_key)
        updated = dict(windows)
        updated[chart_key] = fk
        st.session_state[window_key] = updated
        st.session_state[selected_key] = selected
        st.session_state[rendered_key] = selected
    if st.session_state.get(selected_key) != selected:
        st.session_state[selected_key] = selected

    record = records[selected]
    start_s = (signal_state.load_start + record.start) / signal_state.fs
    end_s = (signal_state.load_start + record.end) / signal_state.fs
    canonical = "v2_auto" if mode == "v2" else mode
    v1_record = (
        record
        if canonical == "legacy"
        else analysis.find_pair(signal_state.legacy_records, record.start, record.end)
    )
    v2_record = (
        record
        if canonical == "v2_ecg"
        else analysis.find_pair(signal_state.v2_records, record.start, record.end)
    )
    pair = explanations.explain_pair(
        record=record,
        v1_record=v1_record,
        v2_record=v2_record,
        mode=mode,
        threshold=threshold,
        legacy_threshold=legacy_threshold,
        v2_threshold=signal_state.v2_threshold,
        reject_threshold=reject_threshold,
        load_start=signal_state.load_start,
        index=selected,
        count=len(records),
    )

    chart_col, summary_col = st.columns([2, 1])
    with chart_col:
        points = components.render_signal_chart(
            signal_state,
            key=chart_key,
            figure_key=str(fk),
            selected_rr=selected,
            show_original=show_original,
            show_other=show_other,
            show_ppg=show_ppg,
        )
        nav_cols = st.columns([1, 4, 1, 2.2])
        prev_clicked = nav_cols[0].button(
            "‹", key=f"{key}_prev", disabled=selected <= 0
        )
        next_clicked = nav_cols[2].button(
            "›", key=f"{key}_next", disabled=selected >= len(records) - 1
        )
        nav_cols[1].markdown(
            f"**RR {selected + 1} из {len(records)} · {start_s:.2f}–{end_s:.2f} с · "
            f"{explanations.format_ms(record.duration_s)}**"
        )
        if prev_clicked or next_clicked:
            new_selected = selected - 1 if prev_clicked else selected + 1
            new_selected = _clamp_index(new_selected, len(records))
            st.session_state[selected_key] = new_selected
            st.session_state[select_key] = new_selected
            st.session_state[rendered_key] = new_selected
            components.clear_rr_selection(chart_key)
            st.rerun()

        if st.session_state.get(select_key) != selected:
            st.session_state[select_key] = selected

        def _format_rr(index: int) -> str:
            item = records[index]
            return f"RR {index + 1} · {explanations.format_ms(item.duration_s)}"

        # Значение уже лежит в session_state[select_key], поэтому index не
        # передаём: иначе Streamlit предупреждает о двойном задании значения.
        nav_cols[3].selectbox(
            "Выбрать RR",
            options=list(range(len(records))),
            format_func=_format_rr,
            key=select_key,
            label_visibility="collapsed",
        )
        st.session_state[rendered_key] = selected

        clicked = components.handle_rr_selection(
            points,
            key=chart_key,
            figure_key=str(fk),
            current_index=selected,
            count=len(records),
        )
        if clicked is not None:
            st.session_state[selected_key] = clicked
            st.rerun()

    with summary_col:
        st.caption(pair.mode.chart_caption)
        _render_decision_cards(pair, mode)

    vis_start_s = signal_state.vis_start / signal_state.fs
    vis_end_s = signal_state.vis_end / signal_state.fs
    components.render_counters(
        signal_state.counts,
        source_label=signal_state.source_label,
        title="Счётчики решений",
        mode_label=explanations.MODE_LABELS.get(pair.mode.mode, pair.mode.mode),
        area_label=f"видимый участок {vis_start_s:.1f}–{vis_end_s:.1f} с",
    )
    if show_metrics:
        components.render_metrics(
            signal_state.metrics,
            source_label=signal_state.source_label,
            title="Метрики относительно эталона",
        )

    _render_origin_expander(
        pair,
        threshold=threshold,
        accept_threshold=accept_threshold,
        reject_threshold=reject_threshold,
    )
    _render_features_expander(record, signal_state, selected=selected)
    if show_table:
        with st.expander("Все интервалы", expanded=False):
            components.render_rr_table(
                records,
                signal_state.fs,
                signal_state.load_start,
                selected_index=selected,
            )

    if show_comparison:
        comparison_source = (
            "известные синтетические пики"
            if signal_state.use_passed_peaks
            else "исходные детекции того же метода"
        )
        components.render_comparison(
            signal_state.legacy_records,
            signal_state.v2_records,
            signal_state.legacy_counts,
            signal_state.v2_counts,
            signal_state.fs,
            signal_state.load_start,
            legacy_threshold=legacy_threshold,
            v2_threshold=signal_state.v2_threshold,
            source_label=comparison_source,
            active_mode=mode,
            active_threshold=threshold,
            active_record=record,
            active_counts=signal_state.counts,
        )
    return selected


def _example_default_selected(
    example_id: str, signal_state: data_access.SignalState
) -> int:
    if example_id == "deleted_peak":
        for index, record in enumerate(signal_state.visible_records):
            if not record.gap and abs(record.duration_s - 1.6) < 0.05:
                return index
    return 0


def render_example_tab(
    spec: data_access.RecordSpec,
    config: Mapping[str, Any],
    *,
    example_id: str,
    selected_key: str,
    chart_key: str,
    default_selected: int | None = None,
) -> None:
    """Вкладка учебного примера: условие и разбор выбранной пары."""
    threshold = float(data_access.default_threshold(config, "v2_ecg"))
    params = rejection_params(dict(config))
    try:
        signal_state = data_access.compute_signal_state(
            spec,
            start_s=spec.default_start_s,
            end_s=spec.default_end_s,
            detector=data_access.default_detector(config),
            mode="v2_ecg",
            threshold=threshold,
            noise_kind="none",
            noise_variant="control",
            noise_channel="ecg",
            noise_level=0.25,
            seed=int(config.get("seed", 20261219)),
            config=config,
            use_passed_peaks=True,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    condition = explanations.explain_condition(example_id, signal_state)
    if default_selected is None:
        default_selected = _example_default_selected(example_id, signal_state)
    render_rr_analysis(
        signal_state,
        key=chart_key,
        selected_key=selected_key,
        mode="v2_ecg",
        threshold=threshold,
        accept_threshold=float(params.get("accept_threshold", threshold)),
        reject_threshold=float(params.get("reject_threshold", 0.35)),
        legacy_threshold=signal_state.legacy_threshold,
        condition=condition,
        default_selected=default_selected,
    )


def _control_case_target_index(
    signal_state: data_access.SignalState, control_case: str
) -> int | None:
    summary = data_access.control_case_summary(control_case)
    if summary is None:
        return None
    target_start = (
        summary["start"] - signal_state.spec.segment_offset - signal_state.load_start
    )
    target_end = (
        summary["end"] - signal_state.spec.segment_offset - signal_state.load_start
    )
    for index, record in enumerate(signal_state.visible_records):
        if record.start == target_start and record.end == target_end:
            return index
    return None


def _apply_quick_jump(config: Mapping[str, Any], target: Mapping[str, Any]) -> None:
    defaults = default_signal_settings(config)
    settings = replace(
        defaults,
        group=str(target["group_id"]),
        segment=str(target["segment_id"]),
        start_s=float(target["start_s"]),
        end_s=float(target["end_s"]),
        detector=str(target.get("detector") or defaults.detector),
        control_case=target.get("control_case"),
        selected_rr=None,
    )
    apply_settings(settings)
    st.session_state[_last_settings_key()] = settings
    st.session_state[state.KEY_SIGNAL_LAST_GROUP] = settings.group
    st.session_state[state.KEY_SIGNAL_LAST_SEGMENT] = settings.segment
    state.flash(state.KEY_SIGNAL_FLASH, str(target["message"]))


def _reset_signal_defaults(config: Mapping[str, Any]) -> None:
    status = data_access.frozen_config_status()
    defaults = default_signal_settings(config)
    apply_settings(defaults)
    st.session_state[_last_settings_key()] = defaults
    st.session_state[state.KEY_SIGNAL_LAST_GROUP] = defaults.group
    st.session_state[state.KEY_SIGNAL_LAST_SEGMENT] = defaults.segment
    state.flash(state.KEY_SIGNAL_FLASH, explanations.reset_message(status, config))


def _render_record_controls(
    config: Mapping[str, Any],
) -> tuple[data_access.RecordSpec, SignalSettings, Mapping[str, Any]]:
    """Виджеты вкладки записи; возвращает запись, снимок настроек и статус."""
    groups = data_access.list_record_groups()
    group_titles = {group.id: group.title for group in groups}
    st.subheader("Запись и участок")
    jump_cols = st.columns(len(data_access.QUICK_JUMPS))
    for column, name in zip(jump_cols, data_access.QUICK_JUMPS):
        target = data_access.quick_jump_target(name)
        if target.get("available"):
            if column.button(name, key=f"quick_jump_{name}"):
                _apply_quick_jump(config, target)
                st.rerun()
        else:
            column.button(name, key=f"quick_jump_{name}", disabled=True)
            column.caption("данные не найдены")
    flash_message = state.pop_flash(state.KEY_SIGNAL_FLASH)
    if flash_message:
        st.info(flash_message)
    group_ids = [group.id for group in groups]
    if not group_ids:
        raise ValueError("Нет доступных записей и примеров.")
    if st.session_state.get(state.KEY_SIGNAL_GROUP) not in group_ids:
        st.session_state[state.KEY_SIGNAL_GROUP] = group_ids[0]
    st.selectbox(
        "Запись или пример",
        group_ids,
        key=state.KEY_SIGNAL_GROUP,
        format_func=lambda value: group_titles.get(value, value),
    )
    group_id = str(st.session_state[state.KEY_SIGNAL_GROUP])
    group = next(g for g in groups if g.id == group_id)
    segment_ids = [spec.id for spec in group.segments]
    if st.session_state.get(state.KEY_SIGNAL_SEGMENT) not in segment_ids:
        st.session_state[state.KEY_SIGNAL_SEGMENT] = segment_ids[0]
    if len(segment_ids) > 1:
        segment_titles = {
            spec.id: spec.segment or spec.title for spec in group.segments
        }
        st.selectbox(
            "Сегмент (файл-сегмент MIMIC)",
            segment_ids,
            key=state.KEY_SIGNAL_SEGMENT,
            format_func=lambda value: segment_titles.get(value, value),
        )
    else:
        st.session_state[state.KEY_SIGNAL_SEGMENT] = segment_ids[0]
        st.caption(f"Сегмент: {group.segments[0].segment or '—'}")
    segment_id = str(st.session_state[state.KEY_SIGNAL_SEGMENT])
    spec = next(s for s in group.segments if s.id == segment_id)
    last_group = st.session_state.get(state.KEY_SIGNAL_LAST_GROUP)
    last_segment = st.session_state.get(state.KEY_SIGNAL_LAST_SEGMENT)
    if last_group != group_id or last_segment != segment_id:
        st.session_state[state.KEY_SIGNAL_START] = float(spec.default_start_s)
        st.session_state[state.KEY_SIGNAL_END] = float(spec.default_end_s)
        st.session_state[state.KEY_SIGNAL_LAST_GROUP] = group_id
        st.session_state[state.KEY_SIGNAL_LAST_SEGMENT] = segment_id
    st.caption(
        f"Запись: {spec.title}; fs={spec.fs} Гц; длительность "
        f"{spec.duration_s:.1f} с ({spec.n_samples} отсчётов); "
        f"каналы: {', '.join(spec.channels)}."
    )
    if not spec.has_ecg:
        st.warning(
            "ЭКГ-отведение не найдено: детекция R-пиков отключена; "
            "доступен только канал PPG (PLETH)."
        )
    elif not spec.has_ppg:
        st.caption("PPG отсутствует: доступен только канал ЭКГ.")
    time_cols = st.columns(2)
    time_cols[0].number_input(
        "Начало, с",
        min_value=0.0,
        max_value=float(spec.duration_s),
        step=1.0,
        key=state.KEY_SIGNAL_START,
    )
    time_cols[1].number_input(
        "Конец, с",
        min_value=0.0,
        max_value=float(spec.duration_s),
        step=1.0,
        key=state.KEY_SIGNAL_END,
    )
    st.subheader("Детектор, браковщик и порог")
    param_cols = st.columns(3)
    param_cols[0].selectbox(
        "Детектор",
        list(data_access.DETECTORS),
        key=state.KEY_SIGNAL_DETECTOR,
    )
    param_cols[1].selectbox(
        "Режим фильтрации",
        list(data_access.REJECTION_MODES),
        key=state.KEY_SIGNAL_MODE,
    )
    mode_value = str(st.session_state.get(state.KEY_SIGNAL_MODE, "v2_ecg"))
    status = data_access.frozen_config_status()
    default_v2_threshold = data_access.default_threshold(config, "v2_ecg")
    param_cols[2].slider(
        "Порог (локальный эксперимент)",
        min_value=0.30,
        max_value=0.95,
        step=0.01,
        key=state.KEY_SIGNAL_THRESHOLD,
        disabled=mode_value == "no_rejection",
    )
    if status.get("ok"):
        st.caption(
            f"Зафиксированный порог v2_ecg: {default_v2_threshold:.2f} "
            "(frozen_config.json). Локальное изменение порога не меняет "
            "зафиксированные параметры."
        )
        reset_label = "Вернуть зафиксированные параметры"
    else:
        source = status.get("source") or "встроенные значения"
        st.caption(
            f"Демонстрационный порог v2_ecg: {default_v2_threshold:.2f} "
            f"(источник: {source}; это не зафиксированная рабочая конфигурация). "
            "Локальное изменение порога не меняет демонстрационные настройки."
        )
        reset_label = "Вернуть демонстрационные настройки"
    st.button(
        reset_label,
        key="signal_reset",
        on_click=_reset_signal_defaults,
        args=(config,),
    )
    with st.expander("Помеха, seed и дополнительные каналы", expanded=False):
        noise_cols = st.columns(4)
        noise_kind = noise_cols[0].selectbox(
            "Тип помехи",
            list(data_access.NOISE_KINDS),
            key=state.KEY_SIGNAL_NOISE_KIND,
        )
        variants = data_access.NOISE_VARIANTS.get(noise_kind, ("control",))
        if st.session_state.get(state.KEY_SIGNAL_NOISE_VARIANT) not in variants:
            st.session_state[state.KEY_SIGNAL_NOISE_VARIANT] = variants[0]
        noise_cols[1].selectbox(
            "Вариант",
            list(variants),
            key=state.KEY_SIGNAL_NOISE_VARIANT,
        )
        if not spec.has_ecg:
            channels = ["ppg"]
        elif spec.has_ppg:
            channels = list(data_access.NOISE_CHANNELS)
        else:
            channels = ["ecg"]
        if st.session_state.get(state.KEY_SIGNAL_NOISE_CHANNEL) not in channels:
            st.session_state[state.KEY_SIGNAL_NOISE_CHANNEL] = channels[0]
        noise_cols[2].selectbox(
            "Канал",
            channels,
            key=state.KEY_SIGNAL_NOISE_CHANNEL,
        )
        noise_cols[3].selectbox(
            "Интенсивность",
            list(data_access.NOISE_LEVELS),
            key=state.KEY_SIGNAL_NOISE_LEVEL,
        )
        seed_cols = st.columns(2)
        seed_cols[0].number_input(
            "Seed помехи",
            min_value=0,
            max_value=2_147_483_647,
            step=1,
            key=state.KEY_SIGNAL_SEED,
        )
        if noise_kind in ("none", "control"):
            st.caption("Помеха не применяется.")
        else:
            st.caption(
                "Помеха применяется к загруженному участку с контекстом; "
                "реализация кэшируется по сценарию и seed."
            )
        check_cols = st.columns(3)
        check_cols[0].checkbox(
            "Показывать исходный сигнал",
            key=state.KEY_SIGNAL_SHOW_ORIGINAL,
        )
        check_cols[1].checkbox(
            "Показывать второй детектор",
            key=state.KEY_SIGNAL_SHOW_OTHER,
        )
        if spec.has_ppg:
            check_cols[2].checkbox(
                "Показывать PPG",
                key=state.KEY_SIGNAL_SHOW_PPG,
            )
    settings = settings_from_state()
    previous = st.session_state.get(_last_settings_key())
    transition = detect_transition(previous, settings)
    if transition is not None:
        if transition.reset_control_case:
            st.session_state[state.KEY_SIGNAL_CONTROL_CASE] = None
        if transition.reset_selection:
            st.session_state[state.KEY_SIGNAL_SELECTED_RR] = None
            components.clear_rr_selection("signal_chart")
        st.info(transition.message)
    st.session_state[_last_settings_key()] = settings
    return spec, settings, status


def _render_config_diff(
    config: Mapping[str, Any],
    settings: SignalSettings,
    status: Mapping[str, Any],
) -> None:
    diff = explanations.explain_verified_config_diff(config, asdict(settings), status)
    if not status.get("ok"):
        source = status.get("source") or "встроенные значения"
        st.warning(
            f"Рабочая конфигурация не проверена: {status.get('reason')}. "
            f"Демонстрационные настройки взяты из {source}; это не зафиксированная "
            "рабочая конфигурация. Итоговая оценка по реальным меткам отключена."
        )
        if diff.differences:
            st.caption("Отличия от исходных настроек: " + " ".join(diff.differences))
        st.caption(diff.reset_text)
    else:
        st.caption(diff.text)


def _render_x02_note(
    spec: data_access.RecordSpec, signal_state: data_access.SignalState
) -> None:
    x02 = explanations.explain_x02(
        spec, signal_state, data_access.x02_whole_record_summary()
    )
    st.info(x02.visible_text)
    if x02.whole_record_text:
        st.markdown(x02.whole_record_text)
    if x02.warning:
        st.warning(x02.warning)


def _render_control_case_note(
    signal_state: data_access.SignalState, control_case: str
) -> None:
    summary = data_access.control_case_summary(control_case)
    if summary is None:
        return
    reasons_text = ", ".join(summary["reasons"]) or "—"
    st.markdown(
        f"**Сохранённый контрольный случай {control_case}** "
        f"(поток пиков {summary['method']}): проблемный RR "
        f"**{summary['duration_s']:.3f} с**, решение "
        f"**{components.decision_badge(summary['decision'])}**, "
        f"score {components.format_score(summary['score'])}, причины "
        f"`{reasons_text}`. Пики восстановлены из сохранённого потока "
        "с блоком и стыком с предыдущим, без повторной детекции на "
        "коротком участке."
    )


def _render_free_recalculation(
    spec: data_access.RecordSpec,
    config: Mapping[str, Any],
    settings: SignalSettings,
) -> None:
    try:
        free_state = data_access.compute_signal_state(
            spec,
            config=config,
            **compute_kwargs(settings, control_case=None, use_passed_peaks=False),
        )
    except ValueError as exc:
        st.warning(f"Свободный перерасчёт недоступен: {exc}")
        return
    st.subheader("Свободный перерасчёт на выбранном участке")
    st.caption(
        "Детектор заново на коротком участке; это отдельный расчёт "
        "и он не заменяет сохранённый контрольный случай."
    )
    components.render_counters(
        free_state.counts,
        source_label=free_state.source_label,
    )
    if free_state.visible_records:
        longest = max(free_state.visible_records, key=lambda r: r.duration_s)
        st.caption(
            "Самый длинный RR при свободном перерасчёте: "
            f"{longest.duration_s:.3f} с "
            f"({components.decision_badge(longest.label)})."
        )


def _render_noise_details(signal_state: data_access.SignalState) -> None:
    if not signal_state.details:
        return
    st.subheader("Параметры применённой помехи")
    detail_rows = [
        {
            "канал": item.get("channel"),
            "тип": item.get("kind"),
            "вариант": item.get("variant"),
            "начало, отсч.": item.get("start"),
            "конец, отсч.": item.get("stop"),
            "длительность, с": round(float(item.get("duration_s", 0.0)), 3),
            "SNR, дБ": item.get("snr_db"),
            "seed": item.get("seed"),
        }
        for item in signal_state.details
    ]
    st.dataframe(detail_rows, hide_index=True, width="stretch")


def render_record_tab(config: Mapping[str, Any]) -> None:
    """Вкладка «Запись и настройки»: управление, переходы и разбор RR."""
    _ensure_signal_defaults(config)
    try:
        spec, settings, status = _render_record_controls(config)
    except ValueError as exc:
        st.warning(str(exc))
        return
    _render_config_diff(config, settings, status)
    control_case = st.session_state.get(state.KEY_SIGNAL_CONTROL_CASE)
    try:
        signal_state = data_access.compute_signal_state(
            spec,
            config=config,
            **compute_kwargs(
                settings, control_case=control_case, use_passed_peaks=False
            ),
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    if spec.record == "x02":
        _render_x02_note(spec, signal_state)
    if signal_state.x.shape[0] == 0:
        for message in signal_state.messages:
            st.warning(message)
        return
    st.markdown(f"**Источник пиков:** {signal_state.peak_source_label}")
    st.caption(
        f"Активный режим: {explanations.MODE_LABELS.get(settings.mode, settings.mode)}; "
        f"порог: {explanations.format_threshold(settings.threshold)}."
    )
    default_selected: int | None = None
    if control_case and signal_state.control_case == control_case:
        _render_control_case_note(signal_state, str(control_case))
        default_selected = _control_case_target_index(signal_state, str(control_case))
    if default_selected is None:
        default_selected = 0
    params = rejection_params(dict(config))
    render_rr_analysis(
        signal_state,
        key="signal_chart",
        selected_key=state.KEY_SIGNAL_SELECTED_RR,
        mode=settings.mode,
        threshold=settings.threshold,
        accept_threshold=float(params.get("accept_threshold", settings.threshold)),
        reject_threshold=float(params.get("reject_threshold", 0.35)),
        legacy_threshold=signal_state.legacy_threshold,
        default_selected=default_selected,
        show_original=settings.show_original,
        show_other=settings.show_other,
        show_ppg=settings.show_ppg,
    )
    if control_case and signal_state.control_case == control_case:
        _render_free_recalculation(spec, config, settings)
    _render_noise_details(signal_state)
