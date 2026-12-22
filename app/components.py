"""Общий компонент графика и редактора для обоих режимов приложения."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app import data_access
from app.explanations import (
    DECISION_SYMBOL,
    DECISION_SYMBOLS,
    DECISION_TEXT,
    MODE_LABELS,
    REASON_RU,
    REASON_TEXT,
    decision_badge,
    decision_symbol,
    decision_text,
    format_ms,
    format_score,
    format_threshold,
    format_value,
    reason_text,
)
from app.intervals import IntervalRecord
from vkr import data as data_mod

__all__ = [
    "BLIND_FORBIDDEN_TOKENS",
    "DECISION_COLORS",
    "DECISION_SYMBOL",
    "DECISION_SYMBOLS",
    "DECISION_TEXT",
    "REASON_RU",
    "REASON_TEXT",
    "FeatureRow",
    "audit_blind_figure",
    "build_blind_figure",
    "build_signal_figure",
    "clear_rr_selection",
    "decision_badge",
    "decision_symbol",
    "decision_text",
    "extract_selection_points",
    "feature_table_rows",
    "format_ms",
    "format_score",
    "format_threshold",
    "format_value",
    "handle_rr_selection",
    "minmax_decimate",
    "reason_text",
    "render_blind_chart",
    "render_comparison",
    "render_counters",
    "render_metrics",
    "render_rr_detail",
    "render_rr_table",
    "render_signal_chart",
]

DECISION_COLORS = {
    "accept": "#2e7d32",
    "review": "#b26a00",
    "reject": "#c62828",
    "gap": "#616161",
}

BLIND_FORBIDDEN_TOKENS = (
    "patient",
    "record",
    "split",
    "category",
    "reason",
    "quality",
    "segment",
    "diagnosis",
    "neurokit",
    "xqrs",
    "legacy",
    "v2",
    "detector",
    "decision",
    "score",
    "ppg",
    "private",
    "key.csv",
    "auto_peaks",
    "labels1",
    "labels2",
    "label",
)


def _abs_sample(value: Any, load_start: int) -> Any:
    """Переводит отсчёт признака из загруженного среза в абсолютный."""
    if value is None:
        return None
    try:
        return int(load_start + int(value))
    except TypeError, ValueError:
        return value


@dataclass(frozen=True)
class FeatureRow:
    """Строка технической таблицы признаков одного RR."""

    name: str
    value: str
    unit: str
    group: str


# (имя, источник, единица, группа, вид). Смещение load_start прибавляется
# только к виду "sample" (координатам-отсчётам), длительности и счётчики
# остаются как есть.
_FEATURE_TABLE_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    # Решение.
    ("score", "record", "—", "Решение", "score"),
    ("legacy_score", "record", "—", "Решение", "score"),
    ("reasons", "record", "—", "Решение", "reasons"),
    ("legacy_reasons_pair", "record", "—", "Решение", "pair"),
    # Интервал.
    ("start", "feature", "отсч.", "Интервал", "sample"),
    ("end", "feature", "отсч.", "Интервал", "sample"),
    ("duration_s", "feature", "с", "Интервал", "value"),
    # Ритм.
    ("local_median_rr_s", "feature", "с", "Ритм", "value"),
    ("local_mad_rr_s", "feature", "с", "Ритм", "value"),
    ("neighbor_count", "feature", "шт.", "Ритм", "value"),
    ("rr_ratio_to_median", "feature", "—", "Ритм", "value"),
    ("near_double_rr", "feature", "—", "Ритм", "value"),
    ("short_pair_sum_s", "feature", "с", "Ритм", "value"),
    ("detector_disagreement", "feature", "—", "Ритм", "value"),
    # Сигнал.
    ("longest_equal_s", "feature", "с", "Сигнал", "value"),
    ("longest_equal_fraction", "feature", "доля", "Сигнал", "value"),
    ("longest_near_constant_s", "feature", "с", "Сигнал", "value"),
    ("low_variability_s", "feature", "с", "Сигнал", "value"),
    ("saturation_fraction", "feature", "доля", "Сигнал", "value"),
    ("flat_start", "extra", "отсч.", "Сигнал", "sample"),
    ("flat_end", "extra", "отсч.", "Сигнал", "sample"),
    ("near_constant_start", "extra", "отсч.", "Сигнал", "sample"),
    ("near_constant_end", "extra", "отсч.", "Сигнал", "sample"),
    ("low_variability_start", "extra", "отсч.", "Сигнал", "sample"),
    ("low_variability_end", "extra", "отсч.", "Сигнал", "sample"),
    ("saturation_duration_s", "extra", "с", "Сигнал", "value"),
    ("saturation_start", "extra", "отсч.", "Сигнал", "sample"),
    ("saturation_end", "extra", "отсч.", "Сигнал", "sample"),
    # Кандидат и лишний пик.
    ("internal_candidates", "feature", "шт.", "Кандидат", "value"),
    ("internal_candidate_score", "extra", "—", "Кандидат", "value"),
    ("internal_candidate_sample", "extra", "отсч.", "Кандидат", "sample"),
    ("weak_internal_candidates", "extra", "шт.", "Кандидат", "value"),
    ("extra_peak", "extra", "—", "Кандидат", "value"),
    ("extra_peak_sample", "extra", "отсч.", "Кандидат", "sample"),
    ("extra_peak_score", "feature", "—", "Кандидат", "value"),
    ("edge_peak", "extra", "—", "Кандидат", "value"),
    ("neighbor_deficit", "extra", "—", "Кандидат", "value"),
    ("long_rr", "extra", "—", "Кандидат", "value"),
    # PPG.
    ("ppg_requested", "record", "—", "PPG", "value"),
    ("ppg_available", "record", "—", "PPG", "value"),
    ("ppg_influenced", "record", "—", "PPG", "value"),
    ("ppg_consistent", "feature", "—", "PPG", "value"),
    ("ppg_alert", "extra", "—", "PPG", "value"),
    ("ppg_missed_pulse", "extra", "—", "PPG", "value"),
    ("ppg_delay_s", "extra", "с", "PPG", "value"),
    ("ppg_assigned_fraction", "extra", "доля", "PPG", "value"),
    ("ppg_delay_consistency", "extra", "доля", "PPG", "value"),
    ("ppg_delay_mad_s", "extra", "с", "PPG", "value"),
    ("ppg_reason", "extra", "—", "PPG", "value"),
    ("ppg_sign", "extra", "—", "PPG", "value"),
    # Прочее.
    ("legacy_reasons", "extra", "—", "Legacy", "value"),
    ("scale", "extra", "—", "Прочее", "value"),
)


def feature_table_rows(
    record: IntervalRecord,
    fs: int,
    load_start: int,
    *,
    include_scores: bool = True,
) -> list[FeatureRow]:
    """Единая техническая таблица признаков и ``extra`` для одного RR.

    ``load_start`` прибавляется один раз только к координатам-отсчётам;
    длительности и счётчики остаются без смещения. ``None`` и ``0``
    различаются: ``None`` — «нет оценки», ``0`` — «0». Флаг
    ``ppg_influenced`` берётся из записи, а не из признаков.
    """
    features = record.features
    extra = features.extra if features is not None else {}
    rows: list[FeatureRow] = []
    for name, source, unit, group, kind in _FEATURE_TABLE_SPECS:
        if not include_scores and name in ("score", "legacy_score"):
            continue
        if source == "record":
            value: Any = getattr(record, name, None)
        elif source == "feature":
            value = getattr(features, name, None) if features is not None else None
        else:
            value = extra.get(name) if extra else None
        if kind == "sample":
            text = format_value(_abs_sample(value, load_start))
        elif kind == "score":
            text = format_score(value)
        elif kind == "reasons":
            text = ", ".join(record.reasons) if record.reasons else "—"
        elif kind == "pair":
            pair = [item for item in record.legacy_reasons_pair if item]
            text = ", ".join(pair) if pair else "нет оценки"
        else:
            text = format_value(value)
        rows.append(FeatureRow(name=name, value=text, unit=unit, group=group))
    return rows


def minmax_decimate(
    t: np.ndarray, y: np.ndarray, max_points: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    """Децимация для отображения с сохранением минимумов и максимумов.

    Разрывы (NaN) сохраняются: соседние конечные участки не соединяются.
    """
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(t_arr) <= max_points:
        return t_arr, y_arr
    finite = np.isfinite(y_arr)
    runs = data_mod.runs(finite)
    if len(runs) == 0:
        return t_arr[:1], y_arr[:1]
    total = len(t_arr)
    out_t: list[float] = []
    out_y: list[float] = []
    for run_index, (a, b) in enumerate(runs):
        if run_index > 0:
            out_t.append(float("nan"))
            out_y.append(float("nan"))
        seg_t = t_arr[a:b]
        seg_y = y_arr[a:b]
        n = len(seg_y)
        if n <= 2:
            out_t.extend(float(v) for v in seg_t)
            out_y.extend(float(v) for v in seg_y)
            continue
        budget = max(2, int(round(max_points * n / total)))
        bucket = max(1, int(np.ceil(n / max(1, budget // 2))))
        for start in range(0, n, bucket):
            end = min(n, start + bucket)
            chunk = seg_y[start:end]
            i_min = start + int(np.argmin(chunk))
            i_max = start + int(np.argmax(chunk))
            if i_min == i_max:
                out_t.append(float(seg_t[i_min]))
                out_y.append(float(seg_y[i_min]))
            elif i_min < i_max:
                out_t.extend([float(seg_t[i_min]), float(seg_t[i_max])])
                out_y.extend([float(seg_y[i_min]), float(seg_y[i_max])])
            else:
                out_t.extend([float(seg_t[i_max]), float(seg_t[i_min])])
                out_y.extend([float(seg_y[i_max]), float(seg_y[i_min])])
    return np.asarray(out_t, dtype=float), np.asarray(out_y, dtype=float)


def _add_signal_trace(
    fig: go.Figure,
    row: int,
    t: np.ndarray,
    y: np.ndarray,
    *,
    name: str,
    color: str,
    width: float = 1.0,
    dash: str | None = None,
    opacity: float = 1.0,
    showlegend: bool = True,
    max_points: int = 4000,
    hoverinfo: str | None = None,
) -> None:
    t_dec, y_dec = minmax_decimate(t, y, max_points=max_points)
    fig.add_trace(
        go.Scatter(
            x=t_dec,
            y=y_dec,
            mode="lines",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            opacity=opacity,
            showlegend=showlegend,
            connectgaps=False,
            hoverinfo=hoverinfo,
            hovertemplate="t=%{x:.2f} с<br>%{y:.3f}<extra></extra>",
        ),
        row=row,
        col=1,
    )


def _add_peak_markers(
    fig: go.Figure,
    row: int,
    t: np.ndarray,
    y: np.ndarray,
    *,
    name: str,
    symbol: str,
    color: str,
    size: int = 8,
    customdata: Sequence[Any] | None = None,
    hovertemplate: str | None = None,
    showlegend: bool = True,
) -> None:
    if len(t) == 0:
        return
    fig.add_trace(
        go.Scatter(
            x=np.asarray(t, dtype=float),
            y=np.asarray(y, dtype=float),
            mode="markers",
            name=name,
            marker=dict(symbol=symbol, color=color, size=size),
            customdata=customdata,
            hovertemplate=hovertemplate
            or "t=%{x:.2f} с<br>отсчёт %{customdata}<extra></extra>",
            showlegend=showlegend,
        ),
        row=row,
        col=1,
    )


def _add_rr_row(
    fig: go.Figure,
    row: int,
    records: Sequence[IntervalRecord],
    fs: int,
    load_start: int,
    selected_index: int | None = None,
) -> None:
    if not records:
        return
    for label in ("accept", "review", "reject"):
        xs: list[float] = []
        ys: list[float] = []
        for record in records:
            if record.gap or record.label != label:
                continue
            xs.extend(
                [
                    (load_start + record.start) / fs,
                    (load_start + record.end) / fs,
                    float("nan"),
                ]
            )
            ys.extend([0.0, 0.0, float("nan")])
        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"RR: {decision_badge(label)}",
                    line=dict(color=DECISION_COLORS[label], width=3),
                    hoverinfo="skip",
                    showlegend=True,
                ),
                row=row,
                col=1,
            )
    mid_x: list[float] = []
    mid_y: list[float] = []
    texts: list[str] = []
    colors: list[str] = []
    customdata: list[list[Any]] = []
    for index, record in enumerate(records):
        label = record.label
        mid_x.append((load_start + (record.start + record.end) / 2) / fs)
        mid_y.append(0.0)
        texts.append(decision_symbol(label))
        colors.append(DECISION_COLORS.get(label, "#616161"))
        customdata.append(
            [
                int(load_start + record.start),
                int(load_start + record.end),
                int(index),
                decision_badge(label),
                float(record.duration_s * 1000.0),
                "rr",
                int(index) + 1,
            ]
        )
    fig.add_trace(
        go.Scatter(
            x=mid_x,
            y=mid_y,
            mode="markers+text",
            name="RR-интервалы (клик открывает признаки)",
            text=texts,
            textposition="middle center",
            textfont=dict(color="white", size=11),
            marker=dict(
                size=20,
                color=colors,
                line=dict(width=1, color="white"),
            ),
            customdata=customdata,
            hovertemplate=(
                "RR №%{customdata[6]}<br>"
                "%{customdata[0]}–%{customdata[1]} отсч.<br>"
                "%{customdata[4]:.1f} мс<br>"
                "%{customdata[3]}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    if selected_index is not None and 0 <= selected_index < len(records):
        record = records[selected_index]
        fig.add_trace(
            go.Scatter(
                x=[(load_start + (record.start + record.end) / 2) / fs],
                y=[0.0],
                mode="markers",
                name="Выбранный RR",
                marker=dict(
                    size=28,
                    color="rgba(0,0,0,0)",
                    line=dict(width=2, color="#f9a825"),
                ),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=1,
        )


def _add_noise_masks(
    fig: go.Figure,
    details: Sequence[Mapping[str, Any]],
    fs: int,
    load_start: int,
    vis_lo: int,
    vis_hi: int,
    channel: str,
    row: int,
) -> None:
    for detail in details:
        if str(detail.get("channel")) != channel:
            continue
        start = int(detail.get("start", 0))
        stop = int(detail.get("stop", 0))
        if stop <= vis_lo or start >= vis_hi:
            continue
        x0 = (load_start + max(start, vis_lo)) / fs
        x1 = (load_start + min(stop, vis_hi)) / fs
        if x1 <= x0:
            continue
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(255,152,0,0.18)",
            line_width=0,
            layer="below",
            row=row,
            col=1,
        )


def _add_nan_masks(
    fig: go.Figure,
    t_vis: np.ndarray,
    y_vis: np.ndarray,
    fs: int,
    row: int,
) -> None:
    """Отдельное обозначение пропуска данных (NaN) на панели сигнала."""
    finite = np.isfinite(y_vis)
    if finite.all() or len(t_vis) == 0:
        return
    for a, b in data_mod.runs(~finite):
        if b <= a:
            continue
        x0 = float(t_vis[a])
        x1 = float(t_vis[b - 1]) if b - 1 < len(t_vis) else float(t_vis[-1])
        if x1 <= x0:
            x1 = x0 + 1.0 / fs
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(120,120,120,0.18)",
            line_width=0,
            layer="below",
            row=row,
            col=1,
        )
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=1.0,
            yref="y domain",
            text="пропуск данных",
            showarrow=False,
            font=dict(size=10, color="#616161"),
            row=row,
            col=1,
        )


def _ecg_channel_label(spec: data_access.RecordSpec) -> str:
    channel = spec.ecg_channel
    if channel and channel != "ECG":
        return f"ЭКГ (отведение {channel})"
    return "ЭКГ"


def _ppg_channel_label(spec: data_access.RecordSpec) -> str:
    channel = spec.ppg_channel
    if channel:
        return f"PPG ({channel})"
    return "PPG"


def build_signal_figure(
    state: data_access.SignalState,
    *,
    selected_rr: int | None = None,
    show_original: bool = True,
    show_other: bool = False,
    show_ppg: bool = True,
    max_points: int = 4000,
) -> go.Figure:
    """Синхронные графики ЭКГ/PPG, пиков, помехи и RR-интервалов."""
    fs = state.fs
    vis_lo = state.vis_start - state.load_start
    vis_hi = state.vis_end - state.load_start
    ecg_idx = state.spec.ecg_index
    ppg_idx = state.spec.ppg_index
    has_ecg = ecg_idx is not None and ecg_idx < state.x.shape[1]
    has_ppg = ppg_idx is not None and ppg_idx < state.x.shape[1] and show_ppg
    ecg_label = _ecg_channel_label(state.spec)
    ppg_label = _ppg_channel_label(state.spec)
    if has_ecg and has_ppg:
        nrows = 3
        ecg_row: int | None = 1
        ppg_row: int | None = 2
        rr_row = 3
        row_heights = [0.55, 0.28, 0.17]
        subplot_titles = (ecg_label, ppg_label, "RR-интервалы")
    elif has_ecg:
        nrows = 2
        ecg_row = 1
        ppg_row = None
        rr_row = 2
        row_heights = [0.78, 0.22]
        subplot_titles = (ecg_label, "RR-интервалы")
    elif has_ppg:
        nrows = 2
        ecg_row = None
        ppg_row = 1
        rr_row = 2
        row_heights = [0.78, 0.22]
        subplot_titles = (ppg_label, "RR-интервалы")
    else:
        fig = make_subplots(rows=1, cols=1)
        fig.update_layout(height=300, title="Нет данных для отображения")
        return fig
    fig = make_subplots(
        rows=nrows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )
    if state.x.shape[0] == 0:
        fig.update_layout(height=300, title="Нет данных для отображения")
        return fig
    t_vis = (state.load_start + np.arange(vis_lo, vis_hi)) / fs
    x_vis = state.x[vis_lo:vis_hi]
    y_vis = state.y[vis_lo:vis_hi]
    if has_ecg and ecg_idx is not None and ecg_row is not None:
        ecg_original = x_vis[:, ecg_idx]
        ecg_modified = y_vis[:, ecg_idx]
        changed = not np.array_equal(ecg_original, ecg_modified, equal_nan=True)
        if show_original and changed:
            _add_signal_trace(
                fig,
                ecg_row,
                t_vis,
                ecg_original,
                name=f"{ecg_label} исходная",
                color="#9e9e9e",
                width=0.8,
                opacity=0.8,
                max_points=max_points,
            )
            _add_signal_trace(
                fig,
                ecg_row,
                t_vis,
                ecg_modified,
                name=f"{ecg_label} изменённая",
                color="#1565c0",
                width=1.0,
                max_points=max_points,
            )
        else:
            _add_signal_trace(
                fig,
                ecg_row,
                t_vis,
                ecg_modified,
                name=ecg_label,
                color="#1565c0",
                width=1.0,
                max_points=max_points,
            )
    if has_ppg and ppg_idx is not None and ppg_row is not None:
        ppg_original = x_vis[:, ppg_idx]
        ppg_modified = y_vis[:, ppg_idx]
        ppg_changed = not np.array_equal(ppg_original, ppg_modified, equal_nan=True)
        if show_original and ppg_changed:
            _add_signal_trace(
                fig,
                ppg_row,
                t_vis,
                ppg_original,
                name=f"{ppg_label} исходная",
                color="#9e9e9e",
                width=0.8,
                opacity=0.8,
                max_points=max_points,
            )
            _add_signal_trace(
                fig,
                ppg_row,
                t_vis,
                ppg_modified,
                name=f"{ppg_label} изменённая",
                color="#ef6c00",
                width=1.0,
                max_points=max_points,
            )
        else:
            _add_signal_trace(
                fig,
                ppg_row,
                t_vis,
                ppg_modified,
                name=ppg_label,
                color="#ef6c00",
                width=1.0,
                max_points=max_points,
            )
    if has_ecg and ecg_row is not None:
        _add_noise_masks(
            fig,
            state.details,
            fs,
            state.load_start,
            vis_lo,
            vis_hi,
            "ecg",
            ecg_row,
        )
    if has_ppg and ppg_row is not None:
        _add_noise_masks(
            fig,
            state.details,
            fs,
            state.load_start,
            vis_lo,
            vis_hi,
            "ppg",
            ppg_row,
        )
    if has_ecg and ecg_idx is not None and ecg_row is not None:
        _add_nan_masks(fig, t_vis, y_vis[:, ecg_idx], fs, ecg_row)
    if has_ppg and ppg_idx is not None and ppg_row is not None:
        _add_nan_masks(fig, t_vis, y_vis[:, ppg_idx], fs, ppg_row)
    visible_peaks = state.visible_peaks
    if has_ecg and ecg_idx is not None and ecg_row is not None and len(visible_peaks):
        peak_t = (state.load_start + visible_peaks) / fs
        peak_y = y_vis[visible_peaks - vis_lo, ecg_idx]
        peak_name = state.peak_source_label or (
            "Переданные пики (заданы в примере)"
            if state.use_passed_peaks
            else f"Найденные пики ({state.detector})"
        )
        _add_peak_markers(
            fig,
            ecg_row,
            peak_t,
            peak_y,
            name=peak_name,
            symbol="circle",
            color="#1565c0",
            size=8,
            customdata=[int(state.load_start + p) for p in visible_peaks],
        )
    if (
        has_ecg
        and ecg_idx is not None
        and ecg_row is not None
        and state.visible_reference is not None
        and len(state.visible_reference)
    ):
        ref = state.visible_reference
        ref_t = (state.load_start + ref) / fs
        ref_y = x_vis[ref - vis_lo, ecg_idx]
        if state.spec.reference_source == "machine_n":
            ref_name = "Машинные метки N (Apnea-ECG)"
        else:
            ref_name = "Эталонные пики (синтетика)"
        _add_peak_markers(
            fig,
            ecg_row,
            ref_t,
            ref_y,
            name=ref_name,
            symbol="diamond-open",
            color="#6a1b9a",
            size=10,
            customdata=[int(state.load_start + p) for p in ref],
            showlegend=False,
        )
    if (
        has_ecg
        and ecg_idx is not None
        and ecg_row is not None
        and show_other
        and state.other_peaks is not None
    ):
        other = state.other_peaks[
            (state.other_peaks >= vis_lo) & (state.other_peaks < vis_hi)
        ]
        if len(other):
            _add_peak_markers(
                fig,
                ecg_row,
                (state.load_start + other) / fs,
                y_vis[other - vis_lo, ecg_idx],
                name="Второй детектор (разногласие)",
                symbol="triangle-up",
                color="#8e24aa",
                size=6,
                customdata=[int(state.load_start + p) for p in other],
            )
    excluded_samples: list[int] = []
    if state.visible_reference is not None and len(state.visible_reference):
        ref_set = {int(p) for p in state.visible_reference}
        peak_set = {int(p) for p in visible_peaks}
        excluded_samples = sorted(
            p for p in (ref_set - peak_set) if vis_lo <= p < vis_hi
        )
    candidate_samples: list[int] = []
    if selected_rr is not None and 0 <= selected_rr < len(state.visible_records):
        selected_record = state.visible_records[selected_rr]
        if selected_record.features is not None:
            candidate = selected_record.features.extra.get("internal_candidate_sample")
            if candidate is not None:
                candidate_samples.append(int(candidate))
    else:
        for record in state.visible_records:
            if record.features is None:
                continue
            candidate = record.features.extra.get("internal_candidate_sample")
            if candidate is not None:
                candidate_samples.append(int(candidate))
    candidate_samples = sorted({p for p in candidate_samples if vis_lo <= p < vis_hi})
    if has_ecg and ecg_idx is not None and ecg_row is not None and excluded_samples:
        excl_arr = np.asarray(excluded_samples, dtype=int)
        _add_peak_markers(
            fig,
            ecg_row,
            (state.load_start + excl_arr) / fs,
            y_vis[excl_arr - vis_lo, ecg_idx],
            name="Исключённый пик (убран из списка)",
            symbol="x",
            color="#c62828",
            size=10,
            customdata=[int(state.load_start + p) for p in excl_arr],
        )
    if has_ecg and ecg_idx is not None and ecg_row is not None and candidate_samples:
        cand_arr = np.asarray(candidate_samples, dtype=int)
        cand_y = y_vis[cand_arr - vis_lo, ecg_idx].astype(float)
        finite_y = y_vis[:, ecg_idx][np.isfinite(y_vis[:, ecg_idx])]
        span = float(np.ptp(finite_y)) if len(finite_y) else 1.0
        offset = 0.08 * (span if span > 0 else 1.0)
        if excluded_samples:
            excl_arr = np.asarray(excluded_samples, dtype=int)
            excl_y = y_vis[excl_arr - vis_lo, ecg_idx].astype(float)
            near_tol = max(1, int(round(0.05 * fs)))
            for i, sample in enumerate(cand_arr):
                near = np.abs(excl_arr - sample) <= near_tol
                if near.any():
                    cand_y[i] = max(cand_y[i], float(np.max(excl_y[near]))) + offset
                else:
                    cand_y[i] = cand_y[i] + offset
        else:
            cand_y = cand_y + offset
        _add_peak_markers(
            fig,
            ecg_row,
            (state.load_start + cand_arr) / fs,
            cand_y,
            name="Кандидат v2 (внутренний пик)",
            symbol="diamond",
            color="#ef6c00",
            size=10,
            customdata=[int(state.load_start + p) for p in cand_arr],
        )
    _add_rr_row(
        fig,
        rr_row,
        state.visible_records,
        fs,
        state.load_start,
        selected_index=selected_rr,
    )
    if selected_rr is not None and 0 <= selected_rr < len(state.visible_records):
        record = state.visible_records[selected_rr]
        x0 = (state.load_start + record.start) / fs
        x1 = (state.load_start + record.end) / fs
        for row in range(1, nrows + 1):
            fig.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor="rgba(249,168,37,0.16)",
                line_width=1,
                line_color="#f9a825",
                layer="below",
                row=row,
                col=1,
            )
    fig.update_xaxes(title_text="Время, с", row=nrows)
    if has_ecg and ecg_row is not None:
        fig.update_yaxes(title_text="ЭКГ, мВ", row=ecg_row)
    if has_ppg and ppg_row is not None:
        fig.update_yaxes(title_text="PPG", row=ppg_row)
    fig.update_yaxes(
        title_text="RR",
        row=rr_row,
        range=[-1.0, 1.0],
        showticklabels=False,
        zeroline=False,
    )
    caption_parts: list[str] = []
    if excluded_samples:
        excl_abs = [int(state.load_start + p) for p in excluded_samples]
        caption_parts.append(
            "Исключённый пик: " + ", ".join(f"{p} ({p / fs:.2f} с)" for p in excl_abs)
        )
    if candidate_samples:
        cand_abs = [int(state.load_start + p) for p in candidate_samples]
        caption_parts.append(
            "Кандидат v2: " + ", ".join(f"{p} ({p / fs:.2f} с)" for p in cand_abs)
        )
    if caption_parts:
        fig.add_annotation(
            text="; ".join(caption_parts) + ".",
            xref="paper",
            yref="paper",
            x=0.0,
            y=0,
            yshift=-48,
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=11),
        )
    height = 480 if has_ecg and has_ppg else 400
    fig.update_layout(
        height=height,
        hovermode="closest",
        dragmode="pan",
        clickmode="event+select",
        legend=dict(
            orientation="h",
            yanchor="top",
            yref="container",
            y=1,
            xanchor="left",
            x=0,
            font=dict(size=9),
        ),
        margin=dict(l=55, r=20, t=100, b=80 if caption_parts else 40),
    )
    return fig


def build_blind_figure(
    ecg: np.ndarray,
    fs: int,
    window_id: str,
    peaks: Sequence[int],
    unreadable: Sequence[tuple[int, int]],
    *,
    selected_peak: int | None = None,
    move_mode: bool = False,
    max_points: int = 4000,
) -> go.Figure:
    """График слепого окна с кликом по ЭКГ и отметками рецензента.

    В фигуру не попадают служебные поля, автоматические пики, баллы,
    решения, PPG и ключ соответствия.
    """
    arr = np.asarray(ecg, dtype=float)
    n = len(arr)
    t = np.arange(n, dtype=float) / fs
    fig = make_subplots(rows=1, cols=1)
    _add_signal_trace(
        fig,
        1,
        t,
        arr,
        name="ЭКГ",
        color="#1565c0",
        width=1.0,
        max_points=max_points,
        hoverinfo="skip",
    )
    for start, end in unreadable:
        x0 = start / fs
        x1 = end / fs
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(198,40,40,0.18)",
            line_width=1,
            line_color="rgba(198,40,40,0.6)",
            layer="below",
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=1.0,
            xref="x",
            yref="y domain",
            text="нечитаемо",
            showarrow=False,
            font=dict(size=11, color="#b71c1c"),
        )
    if n > 0:
        if n <= 20000:
            click_samples = np.arange(n, dtype=int)
        else:
            step = max(1, n // 10000)
            click_samples = np.arange(0, n, step, dtype=int)
        fig.add_trace(
            go.Scatter(
                x=click_samples / fs,
                y=arr[click_samples],
                mode="markers",
                name="Клик по ЭКГ",
                marker=dict(size=6, color="rgba(21,101,192,0.01)"),
                customdata=[[int(s), 0] for s in click_samples],
                hovertemplate=(
                    "t=%{x:.2f} с<br>отсчёт %{customdata[0]}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    peak_list = [int(p) for p in peaks if 0 <= int(p) < n]
    if peak_list:
        fig.add_trace(
            go.Scatter(
                x=np.asarray(peak_list, dtype=float) / fs,
                y=arr[peak_list],
                mode="markers",
                name="Отметки",
                marker=dict(symbol="circle", color="#1565c0", size=10),
                customdata=[[p, 1] for p in peak_list],
                hovertemplate="отсчёт %{customdata[0]}<extra></extra>",
                showlegend=True,
            ),
            row=1,
            col=1,
        )
    if selected_peak is not None and selected_peak in peak_list:
        fig.add_trace(
            go.Scatter(
                x=[selected_peak / fs],
                y=[arr[selected_peak]],
                mode="markers",
                name="Выбранная отметка",
                marker=dict(symbol="star", color="#e65100", size=15),
                customdata=[[int(selected_peak), 1]],
                hovertemplate="отсчёт %{customdata[0]}<extra></extra>",
                showlegend=True,
            ),
            row=1,
            col=1,
        )
    title = f"Окно {window_id}"
    if move_mode:
        title += " — перенос выбранной отметки кликом"
    fig.update_layout(
        title=title,
        height=520,
        hovermode="closest",
        dragmode="pan",
        clickmode="event+select",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        margin=dict(l=55, r=20, t=70, b=45),
    )
    fig.update_xaxes(title_text="Время, с")
    fig.update_yaxes(title_text="ЭКГ, мВ")
    return fig


def _collect_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            out.append(str(key))
            _collect_strings(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, out)
    elif value is not None:
        out.append(str(value))


def audit_blind_figure(fig: go.Figure) -> list[str]:
    """Ищет запрещённые подсказки в полях фигуры слепого режима."""
    problems: list[str] = []
    fields: list[str] = []
    for trace in fig.data:
        for attr in (
            "name",
            "hovertemplate",
            "hovertext",
            "text",
            "customdata",
            "legendgroup",
            "meta",
            "xaxis",
            "yaxis",
        ):
            value = getattr(trace, attr, None)
            if value is not None:
                _collect_strings(value, fields)
    layout = fig.layout
    for attr in ("title", "xaxis", "yaxis", "legend", "annotations", "shapes"):
        value = getattr(layout, attr, None)
        if value is not None:
            _collect_strings(value, fields)
    joined = "\n".join(fields).lower()
    for token in BLIND_FORBIDDEN_TOKENS:
        if token in joined:
            problems.append(f"поле фигуры содержит {token!r}")
    return sorted(set(problems))


def extract_selection_points(event: Any) -> list[dict[str, Any]]:
    """Достаёт точки выбора из PlotlyState или словаря."""
    if event is None:
        return []
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, Mapping):
        selection = event.get("selection")
    if selection is None:
        return []
    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, Mapping):
        points = selection.get("points")
    if not points:
        return []
    return [dict(point) for point in points]


def _selected_from_points(points: Sequence[Mapping[str, Any]]) -> int | None:
    """Индекс RR из события выбора: только точки RR с ``customdata[5] == "rr"``."""
    for point in points:
        custom = point.get("customdata")
        if not isinstance(custom, (list, tuple)) or len(custom) < 6:
            continue
        if custom[5] != "rr":
            continue
        try:
            return int(custom[2])
        except TypeError, ValueError:
            continue
    return None


def clear_rr_selection(key: str) -> None:
    """Очищает подпись последнего обработанного события выбора RR."""
    st.session_state.pop(f"{key}_last_event", None)


def handle_rr_selection(
    points: Sequence[Mapping[str, Any]],
    *,
    key: str,
    figure_key: str,
    current_index: int | None,
    count: int,
) -> int | None:
    """Новый индекс RR по событию выбора или ``None``.

    Подпись последнего обработанного события хранится в
    ``st.session_state[f"{key}_last_event"]``. Повторное старое событие после
    перерисовки не возвращает предыдущий выбор. Смена ``figure_key``,
    навигация или сброс очищают подпись.
    """
    selected = _selected_from_points(points)
    if selected is None:
        return None
    state_key = f"{key}_last_event"
    signature = (str(figure_key), int(selected))
    last = st.session_state.get(state_key)
    last_figure: str | None = None
    last_signature: Any = None
    if isinstance(last, Mapping):
        last_figure = last.get("figure_key")
        last_signature = last.get("signature")
    elif last is not None:
        last_signature = last
    if isinstance(last_signature, (list, tuple)):
        last_signature = tuple(last_signature)
    if last_figure is not None and last_figure != str(figure_key):
        st.session_state.pop(state_key, None)
        last_signature = None
    if last_signature == signature:
        return None
    st.session_state[state_key] = {
        "figure_key": str(figure_key),
        "signature": signature,
    }
    if not (0 <= selected < int(count)):
        return None
    if current_index is not None and selected == int(current_index):
        return None
    return selected


def render_signal_chart(
    state: data_access.SignalState,
    *,
    key: str,
    figure_key: str | None = None,
    selected_rr: int | None = None,
    show_original: bool = True,
    show_other: bool = False,
    show_ppg: bool = True,
) -> list[dict[str, Any]]:
    fig = build_signal_figure(
        state,
        selected_rr=selected_rr,
        show_original=show_original,
        show_other=show_other,
        show_ppg=show_ppg,
    )
    event = st.plotly_chart(
        fig,
        key=key,
        on_select="rerun",
        selection_mode="points",
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": "hover"},
    )
    points = extract_selection_points(event)
    if figure_key is not None:
        figure_state_key = f"{key}_figure_key"
        previous = st.session_state.get(figure_state_key)
        if previous != figure_key:
            st.session_state[figure_state_key] = figure_key
            st.session_state.pop(f"{key}_last_event", None)
    return points


def render_blind_chart(
    ecg: np.ndarray,
    fs: int,
    window_id: str,
    peaks: Sequence[int],
    unreadable: Sequence[tuple[int, int]],
    *,
    key: str,
    selected_peak: int | None = None,
    move_mode: bool = False,
) -> list[dict[str, Any]]:
    fig = build_blind_figure(
        ecg,
        fs,
        window_id,
        peaks,
        unreadable,
        selected_peak=selected_peak,
        move_mode=move_mode,
    )
    event = st.plotly_chart(
        fig,
        key=key,
        on_select="rerun",
        selection_mode="points",
        width="stretch",
        config={"scrollZoom": True, "displayModeBar": True},
    )
    return extract_selection_points(event)


def render_counters(
    counts: Mapping[str, int],
    *,
    source_label: str,
    title: str | None = None,
    mode_label: str | None = None,
    area_label: str | None = None,
) -> None:
    if title:
        st.subheader(title)
    proposed = int(counts.get("proposed", 0))
    accept = int(counts.get("accept", 0))
    review = int(counts.get("review", 0))
    reject = int(counts.get("reject", 0))
    gaps = int(counts.get("gaps", 0))
    cols = st.columns(5)
    cols[0].metric("Предложено RR", proposed)
    cols[1].metric("✓ Принято", accept)
    cols[2].metric("? На проверку", review)
    cols[3].metric("✕ Отклонено", reject)
    cols[4].metric("— Разрывы (отдельно)", gaps)
    total = accept + review + reject
    if total != proposed:
        st.error(
            f"Нарушено разбиение: accept + review + reject = {total}, "
            f"proposed = {proposed}"
        )
    else:
        st.caption(
            f"Сумма трёх решений равна числу предложений: "
            f"{accept} + {review} + {reject} = {proposed}. "
            f"Разрывы учитываются отдельно: {gaps}."
        )
    st.caption(f"Источник сравнения: {source_label}.")
    if mode_label or area_label:
        parts: list[str] = []
        if mode_label:
            parts.append(f"Режим: {mode_label}")
        if area_label:
            parts.append(f"Область: {area_label}")
        st.caption(". ".join(parts) + ".")


def render_metrics(
    metrics: Mapping[str, Any] | None,
    *,
    source_label: str,
    title: str = "Метрики относительно эталона",
    area_label: str | None = None,
) -> None:
    if metrics is None:
        st.info(
            "Эталон отсутствует: точность не показывается, доступны только "
            "счётчики и сравнение решений на одних и тех же пиках."
        )
        return
    st.subheader(title)
    st.caption(f"Источник эталона: {source_label}.")
    st.caption(
        "Метрики рассчитаны на видимом участке (не на всей записи); "
        "wrong не оценивается, если эталон выходит за границы участка."
        + (f" Область: {area_label}." if area_label else "")
    )
    values = metrics.get("metrics", {})
    rows: list[dict[str, str]] = []
    for name in (
        "coverage",
        "retained",
        "mae",
        "over50",
        "wrong",
        "review_share",
        "reject_share",
        "se",
        "ppv",
        "f1",
    ):
        item = values.get(name)
        if not isinstance(item, Mapping):
            continue
        value = item.get("value")
        status = item.get("status", "")
        if value is None:
            text = "нет оценки"
        else:
            text = f"{float(value):.4f}"
        rows.append(
            {
                "Метрика": name,
                "Значение": text,
                "Числитель": str(item.get("numerator", "")),
                "Знаменатель": str(item.get("denominator", "")),
                "Статус": str(status),
            }
        )
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")


def render_rr_detail(
    record: IntervalRecord,
    fs: int,
    load_start: int,
    *,
    index: int | None = None,
) -> None:
    start_abs = int(load_start + record.start)
    end_abs = int(load_start + record.end)
    duration_ms = record.duration_s * 1000.0
    if record.gap or record.decision is None:
        st.warning(
            f"RR №{index + 1 if index is not None else '—'}: разрыв "
            f"({start_abs}–{end_abs} отсч., {duration_ms:.1f} мс). "
            "Пара не образует RR-интервал: NaN, разрыв или край участка."
        )
        return
    label = record.label
    st.markdown(
        f"**RR №{index + 1 if index is not None else '—'}** · "
        f"{start_abs}–{end_abs} отсч. · **{duration_ms:.1f} мс** · "
        f"**{decision_badge(label)}**"
    )
    reasons = ", ".join(record.reasons) if record.reasons else "—"
    reason_lines = "; ".join(
        f"{reason} — {reason_text(reason)}" for reason in record.reasons
    )
    st.markdown(
        f"Причины: `{reasons}`" + (f" ({reason_lines})" if reason_lines else "")
    )
    legacy_pair = [item for item in record.legacy_reasons_pair if item]
    if legacy_pair:
        legacy_lines = "; ".join(
            f"{reason} — {reason_text(reason)}" for reason in legacy_pair
        )
        st.markdown(
            f"Причины legacy по пикам: `{', '.join(legacy_pair)}` ({legacy_lines})"
        )
    rows = [
        {
            "Признак": row.name,
            "Значение": row.value,
            "Единица": row.unit,
            "Группа": row.group,
        }
        for row in feature_table_rows(
            record,
            fs,
            load_start,
            include_scores=record.version != "no_rejection",
        )
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def render_rr_table(
    records: Sequence[IntervalRecord],
    fs: int,
    load_start: int,
    *,
    selected_index: int | None = None,
    max_rows: int = 500,
) -> None:
    if not records:
        st.info("RR-интервалов на видимом участке нет.")
        return
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records[:max_rows]):
        table = {
            row.name: row.value
            for row in feature_table_rows(
                record,
                fs,
                load_start,
                include_scores=record.version != "no_rejection",
            )
        }
        rows.append(
            {
                "№": index + 1,
                "начало, отсч.": int(load_start + record.start),
                "конец, отсч.": int(load_start + record.end),
                "длительность, мс": round(record.duration_s * 1000.0, 1),
                "решение": decision_badge(record.label),
                "причины": ", ".join(record.reasons) or "—",
                "score": table.get("score", "нет оценки"),
                "legacy_score": table.get("legacy_score", "нет оценки"),
                "local_median_rr_s": table.get("local_median_rr_s", "нет оценки"),
                "rr_ratio_to_median": table.get("rr_ratio_to_median", "нет оценки"),
                "neighbor_count": table.get("neighbor_count", "нет оценки"),
                "near_double_rr": table.get("near_double_rr", "нет оценки"),
                "detector_disagreement": table.get(
                    "detector_disagreement", "нет оценки"
                ),
                "internal_candidates": table.get("internal_candidates", "нет оценки"),
                "extra_peak_score": table.get("extra_peak_score", "нет оценки"),
                "edge_peak": table.get("edge_peak", "нет оценки"),
                "long_rr": table.get("long_rr", "нет оценки"),
                "neighbor_deficit": table.get("neighbor_deficit", "нет оценки"),
                "ppg_available": table.get("ppg_available", "нет оценки"),
                "ppg_influenced": table.get("ppg_influenced", "нет оценки"),
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    if len(records) > max_rows:
        st.caption(f"Показаны первые {max_rows} из {len(records)} RR-интервалов.")
    if selected_index is not None and 0 <= selected_index < len(records):
        st.caption(f"Выбран RR №{selected_index + 1}.")


def _counts_line(counts: Mapping[str, int]) -> str:
    return (
        f"предложено {counts.get('proposed', 0)}, "
        f"✓ {counts.get('accept', 0)}, "
        f"? {counts.get('review', 0)}, "
        f"✕ {counts.get('reject', 0)}, "
        f"разрывы {counts.get('gaps', 0)}"
    )


def render_comparison(
    legacy_records: Sequence[IntervalRecord],
    v2_records: Sequence[IntervalRecord],
    legacy_counts: Mapping[str, int],
    v2_counts: Mapping[str, int],
    fs: int,
    load_start: int,
    *,
    legacy_threshold: float,
    v2_threshold: float,
    source_label: str,
    active_mode: str | None = None,
    active_threshold: float | None = None,
    active_record: IntervalRecord | None = None,
    active_counts: Mapping[str, int] | None = None,
) -> None:
    """Сравнение v1 и v2_ecg; карточки — с фактическим порогом, таблица — историческая."""
    canonical = "v2_auto" if active_mode == "v2" else active_mode
    v1_card_threshold = (
        float(active_threshold)
        if canonical == "legacy" and active_threshold is not None
        else float(legacy_threshold)
    )
    v2_card_threshold = (
        float(active_threshold)
        if canonical == "v2_ecg" and active_threshold is not None
        else float(v2_threshold)
    )
    v1_card_counts = (
        active_counts
        if canonical == "legacy" and active_counts is not None
        else legacy_counts
    )
    v2_card_counts = (
        active_counts
        if canonical == "v2_ecg" and active_counts is not None
        else v2_counts
    )
    st.subheader("Сравнение v1 (legacy) и v2_ecg на одном входе")
    st.caption(
        f"Одни и те же пики и один и тот же сигнал; источник — {source_label}. "
        f"Историческая версия v1 (legacy), порог "
        f"{format_threshold(legacy_threshold)}; v2_ecg, порог "
        f"{format_threshold(v2_threshold)}."
    )
    if canonical in ("v2_ppg", "v2_auto"):
        mode_label = MODE_LABELS[canonical]
        if active_record is not None:
            st.markdown(
                f"**Активный режим: {mode_label}** (порог "
                f"{format_threshold(active_threshold)}): "
                f"{decision_badge(active_record.label)}, score "
                f"{format_score(active_record.score)}."
            )
        else:
            st.markdown(f"**Активный режим: {mode_label}**.")
        if active_counts is not None:
            st.caption(f"Активный режим: {_counts_line(active_counts)}.")
    cols = st.columns(2)
    with cols[0]:
        st.markdown(f"**v1 (legacy), порог {format_threshold(v1_card_threshold)}**")
        st.write(_counts_line(v1_card_counts))
        if canonical == "legacy" and active_threshold is not None:
            st.caption("Карточка v1 отражает активный порог ползунка.")
            if abs(float(active_threshold) - float(legacy_threshold)) > 1e-9:
                st.caption(
                    "Историческая сводка v1 (порог "
                    f"{format_threshold(legacy_threshold)}): "
                    f"{_counts_line(legacy_counts)}."
                )
    with cols[1]:
        st.markdown(f"**v2_ecg, порог {format_threshold(v2_card_threshold)}**")
        st.write(_counts_line(v2_card_counts))
        if canonical == "v2_ecg" and active_threshold is not None:
            st.caption("Карточка v2 отражает активный порог ползунка.")
            if abs(float(active_threshold) - float(v2_threshold)) > 1e-9:
                st.caption(
                    "Историческая сводка v2_ecg (порог "
                    f"{format_threshold(v2_threshold)}): "
                    f"{_counts_line(v2_counts)}."
                )
    st.caption(
        "Таблица сравнения историческая: v1 (legacy) с порогом "
        f"{format_threshold(legacy_threshold)} и v2_ecg с порогом "
        f"{format_threshold(v2_threshold)}."
    )
    rows: list[dict[str, Any]] = []
    for index, (legacy, v2) in enumerate(zip(legacy_records, v2_records)):
        rows.append(
            {
                "№": index + 1,
                "RR, мс": round(legacy.duration_s * 1000.0, 1),
                "v1 legacy": decision_badge(legacy.label),
                "v2_ecg": decision_badge(v2.label),
                "причины v2": ", ".join(v2.reasons) or "—",
                "score v2": format_score(v2.score),
            }
        )
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
