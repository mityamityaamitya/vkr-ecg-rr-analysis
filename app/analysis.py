"""Единый расчёт видимых RR и сравнений по подготовленному входу.

Модуль не знает про Streamlit, Plotly и каталог записей: ``data_access``
готовит ``AnalysisInput`` (сигнал до и после помехи, границы окна, пики,
источник, эталон, сообщения), а ``analyze`` один раз считает признаки и
решения для активного режима, legacy и v2_ecg.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from app.intervals import (
    IntervalRecord,
    compute_interval_features,
    counts_from_records,
    decide_intervals,
    default_threshold,
    metrics_from_records,
)
from vkr import rejection


@dataclass(frozen=True)
class AnalysisInput:
    """Подготовленные данные для одного расчёта видимого участка.

    Координаты ``load_start``, ``vis_start``, ``vis_end`` и пики заданы в
    отсчётах записи (сегмента); пики внутри ``peaks`` и ``reference_peaks``
    отсчитываются от ``load_start``.
    """

    x: np.ndarray
    y: np.ndarray
    fs: int
    load_start: int
    load_end: int
    vis_start: int
    vis_end: int
    peaks: np.ndarray
    other_peaks: np.ndarray | None
    reference_peaks: np.ndarray | None
    reference_full: np.ndarray | None
    source_label: str
    messages: list[str]
    noise_key: str
    control_case: str | None
    use_passed_peaks: bool
    peak_source: str
    peak_source_label: str
    detector: str
    requested_detector: str
    details: list[dict[str, Any]] = field(default_factory=list)
    n_samples: int = 0


@dataclass(frozen=True)
class AnalysisResult:
    """Результат единого расчёта для активного режима, legacy и v2_ecg."""

    records: list[IntervalRecord]
    visible_records: list[IntervalRecord]
    counts: dict[str, int]
    legacy_records: list[IntervalRecord]
    legacy_counts: dict[str, int]
    v2_records: list[IntervalRecord]
    v2_counts: dict[str, int]
    metrics: dict[str, Any] | None
    legacy_metrics: dict[str, Any] | None
    v2_metrics: dict[str, Any] | None
    visible_peaks: np.ndarray
    visible_reference: np.ndarray | None
    reference_complete: bool
    legacy_threshold: float
    v2_threshold: float


def visible_slice(
    records: Sequence[IntervalRecord], vis_lo: int, vis_hi: int
) -> list[IntervalRecord]:
    """Пары, целиком лежащие в видимом окне ``[vis_lo, vis_hi)``."""
    return [r for r in records if r.start >= vis_lo and r.end < vis_hi]


def reference_complete(
    reference_full: np.ndarray | None, vis_start: int, vis_end: int
) -> bool:
    """Весь эталон записи лежит внутри видимого окна.

    Только тогда метрика ``wrong`` корректна: иначе пик у границы среза может
    не найти пару в усечённом эталоне и завысить долю ошибочных RR.
    """
    return (
        reference_full is not None
        and len(reference_full) > 0
        and bool(np.all((reference_full >= vis_start) & (reference_full < vis_end)))
    )


def find_pair(
    records: Sequence[IntervalRecord], start: int, end: int
) -> IntervalRecord | None:
    """Найти пару по обеим координатам; при отсутствии — ``None``, не ближайший RR."""
    for record in records:
        if int(record.start) == int(start) and int(record.end) == int(end):
            return record
    return None


def analyze(
    inp: AnalysisInput,
    *,
    mode: str,
    threshold: float,
    config: Mapping[str, Any],
) -> AnalysisResult:
    """Посчитать признаки и решения для активного режима, legacy и v2_ecg.

    Признаки кэшируются по данным, пикам и режиму, поэтому смена порога
    пересчитывает только решения. Если активный режим совпадает с v2_ecg,
    один ``FeatureSet`` используется и для активного результата, и для карточки
    v2, чтобы не считать одинаковые признаки дважды.
    """
    cfg = dict(config)
    canonical = rejection.resolve_rejection_mode(mode)
    legacy_threshold = default_threshold(cfg, "legacy")
    v2_threshold = (
        float(threshold) if canonical == "v2_ecg" else default_threshold(cfg, "v2_ecg")
    )
    fs = inp.fs
    y = inp.y
    peaks = inp.peaks
    other_peaks = inp.other_peaks

    feature_set = compute_interval_features(
        y,
        peaks,
        fs,
        canonical,
        cfg,
        other_peaks=other_peaks,
        breaks=None,
        ppg_ok=None,
    )
    records = decide_intervals(feature_set, canonical, float(threshold), cfg)

    if canonical == "legacy":
        legacy_features = feature_set
    else:
        legacy_features = compute_interval_features(
            y,
            peaks,
            fs,
            "legacy",
            cfg,
            other_peaks=other_peaks,
            breaks=None,
            ppg_ok=False,
        )
    legacy_records = decide_intervals(legacy_features, "legacy", legacy_threshold, cfg)

    if canonical == "v2_ecg":
        v2_features = feature_set
        v2_records = (
            records
            if v2_threshold == float(threshold)
            else decide_intervals(v2_features, "v2_ecg", v2_threshold, cfg)
        )
    else:
        v2_features = compute_interval_features(
            y,
            peaks,
            fs,
            "v2_ecg",
            cfg,
            other_peaks=other_peaks,
            breaks=None,
            ppg_ok=False,
        )
        v2_records = decide_intervals(v2_features, "v2_ecg", v2_threshold, cfg)

    vis_lo = inp.vis_start - inp.load_start
    vis_hi = inp.vis_end - inp.load_start
    visible_peaks = peaks[(peaks >= vis_lo) & (peaks < vis_hi)]
    visible_reference = (
        inp.reference_peaks[
            (inp.reference_peaks >= vis_lo) & (inp.reference_peaks < vis_hi)
        ]
        if inp.reference_peaks is not None
        else None
    )
    visible_records = visible_slice(records, vis_lo, vis_hi)
    visible_legacy = visible_slice(legacy_records, vis_lo, vis_hi)
    visible_v2 = visible_slice(v2_records, vis_lo, vis_hi)
    counts = counts_from_records(visible_records)
    legacy_counts = counts_from_records(visible_legacy)
    v2_counts = counts_from_records(visible_v2)
    complete = reference_complete(inp.reference_full, inp.vis_start, inp.vis_end)
    metrics = metrics_from_records(
        visible_records,
        visible_peaks,
        visible_reference,
        fs,
        complete=complete,
    )
    legacy_metrics = metrics_from_records(
        visible_legacy,
        visible_peaks,
        visible_reference,
        fs,
        complete=complete,
    )
    v2_metrics = metrics_from_records(
        visible_v2,
        visible_peaks,
        visible_reference,
        fs,
        complete=complete,
    )
    return AnalysisResult(
        records=records,
        visible_records=visible_records,
        counts=counts,
        legacy_records=legacy_records,
        legacy_counts=legacy_counts,
        v2_records=v2_records,
        v2_counts=v2_counts,
        metrics=metrics,
        legacy_metrics=legacy_metrics,
        v2_metrics=v2_metrics,
        visible_peaks=visible_peaks,
        visible_reference=visible_reference,
        reference_complete=complete,
        legacy_threshold=legacy_threshold,
        v2_threshold=v2_threshold,
    )
