"""Типизированные структуры границ модулей."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DecisionLabel = Literal["accept", "reject", "review"]


@dataclass(frozen=True)
class Peak:
    """Найденный или предложенный пик в отсчётах сигнала."""

    sample: int
    method: str = ""
    score: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class IntervalFeatures:
    """Признаки участка между соседними пиками."""

    start: int
    end: int
    duration_s: float
    longest_equal_s: float = 0.0
    longest_equal_fraction: float = 0.0
    longest_near_constant_s: float = 0.0
    low_variability_s: float = 0.0
    saturation_fraction: float = 0.0
    local_median_rr_s: float | None = None
    local_mad_rr_s: float | None = None
    neighbor_count: int = 0
    rr_ratio_to_median: float | None = None
    near_double_rr: bool = False
    short_pair_sum_s: float | None = None
    detector_disagreement: bool = False
    internal_candidates: int = 0
    extra_peak_score: float | None = None
    ppg_requested: bool = False
    ppg_available: bool = False
    ppg_influenced: bool = False
    ppg_consistent: bool | None = None
    extra: dict[str, float | int | bool | str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """Решение по интервалу: accept, reject или review."""

    label: DecisionLabel
    reasons: tuple[str, ...] = ()
    score: float | None = None
    version: str = "v2"
    ppg_requested: bool = False
    ppg_available: bool = False
    ppg_influenced: bool = False


@dataclass(frozen=True)
class IntervalResult:
    """Результат проверки одного RR-интервала."""

    start: int
    end: int
    duration_s: float
    decision: Decision
    features: IntervalFeatures
    legacy_score: float | None = None
    version: str = "v2"
    ppg_requested: bool = False
    ppg_available: bool = False
    ppg_influenced: bool = False


@dataclass(frozen=True)
class Metrics:
    """Метрика с числителем и знаменателем; пустой знаменатель даёт None."""

    name: str
    numerator: float
    denominator: float
    value: float | None = None
    note: str = ""
