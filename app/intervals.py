"""Признаки и решения по RR-интервалам без Streamlit и без доступа к данным.

Модуль не импортирует ``app.data_access``: сюда перенесены модели признаков и
решений, вызовы ядра ``vkr.*``, применение порога, разрывы, счётчики и метрики.
Кэш признаков живёт здесь же, чтобы смена порога не пересчитывала признаки.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from vkr import decision, ppg, rejection
from vkr.evaluation_v2 import metrics_from_counts
from vkr.interval_rejection import rejection_params
from vkr.next_eval import evaluate_many_stages
from vkr.structures import Decision, IntervalFeatures


def _array_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _config_hash(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def default_threshold(config: Mapping[str, Any], mode: str = "v2_ecg") -> float:
    """Порог режима из конфигурации; для v2_ecg это 0.60 из frozen_config."""
    try:
        return float(rejection.mode_threshold(dict(config), mode))
    except KeyError, ValueError, TypeError:
        return 0.6


@dataclass(frozen=True)
class IntervalFeatureRecord:
    """Признаки и порогонезависимые причины для одной пары соседних пиков."""

    start: int
    end: int
    duration_s: float
    features: IntervalFeatures | None
    legacy_score: float | None
    base_reasons: tuple[str, ...]
    score: float | None
    ppg_requested: bool
    ppg_available: bool
    ppg_influenced: bool
    version: str
    gap: bool = False
    baseline_base_reasons: tuple[str, ...] = ()
    baseline_score: float | None = None
    legacy_reasons_pair: tuple[str, str] = ("", "")
    legacy_scores_pair: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class FeatureSet:
    """Набор признаков по всем парам соседних пиков (включая разрывы)."""

    mode: str
    fs: int
    records: tuple[IntervalFeatureRecord, ...]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntervalRecord:
    """Итоговое решение по паре соседних пиков."""

    start: int
    end: int
    duration_s: float
    decision: Decision | None
    features: IntervalFeatures | None
    legacy_score: float | None
    reasons: tuple[str, ...]
    score: float | None
    ppg_requested: bool
    ppg_available: bool
    ppg_influenced: bool
    version: str
    gap: bool = False
    legacy_reasons_pair: tuple[str, str] = ("", "")
    legacy_scores_pair: tuple[float, float] = (0.0, 0.0)
    ppg_baseline_label: str | None = None

    @property
    def label(self) -> str:
        if self.gap or self.decision is None:
            return "gap"
        return str(self.decision.label)


def _crosses_break(start: int, end: int, breaks: Sequence[int]) -> bool:
    if not breaks:
        return False
    for pos in breaks:
        if start < pos <= end:
            return True
    return False


def _pair_valid(x: np.ndarray, start: int, end: int, breaks: Sequence[int]) -> bool:
    n = len(x)
    if start < 0 or end >= n or end <= start:
        return False
    if not np.isfinite(x[start : end + 1, 0]).all():
        return False
    if _crosses_break(start, end, breaks):
        return False
    return True


def _normalize_breaks(
    breaks: np.ndarray | Sequence[int] | None, n: int
) -> tuple[int, ...]:
    if breaks is None:
        return ()
    arr = np.asarray(breaks)
    if arr.dtype == bool:
        if len(arr) != n:
            raise ValueError("breaks-маска должна совпадать по длине с сигналом")
        return tuple(int(v) for v in np.flatnonzero(arr))
    return tuple(sorted(int(v) for v in arr))


def make_feature_record(
    *,
    start: int,
    end: int,
    fs: int,
    features: IntervalFeatures | None = None,
    legacy_score: float | None = None,
    base_reasons: tuple[str, ...] = (),
    score: float | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
    gap: bool = False,
    baseline_base_reasons: tuple[str, ...] = (),
    baseline_score: float | None = None,
    legacy_reasons_pair: tuple[str, str] = ("", ""),
    legacy_scores_pair: tuple[float, float] = (0.0, 0.0),
) -> IntervalFeatureRecord:
    """Единственный конструктор записи признаков; разрыв обрабатывается здесь."""
    duration_s = (end - start) / fs
    if gap:
        # Разрыв (NaN, край участка или пересечение breaks) не образует RR:
        # признаки и балл не считаются, флаги PPG сбрасываются.
        return IntervalFeatureRecord(
            start=start,
            end=end,
            duration_s=duration_s,
            features=None,
            legacy_score=None,
            base_reasons=("gap",),
            score=None,
            ppg_requested=False,
            ppg_available=False,
            ppg_influenced=False,
            version=version,
            gap=True,
        )
    return IntervalFeatureRecord(
        start=start,
        end=end,
        duration_s=duration_s,
        features=features,
        legacy_score=legacy_score,
        base_reasons=base_reasons,
        score=score,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version,
        gap=False,
        baseline_base_reasons=baseline_base_reasons,
        baseline_score=baseline_score,
        legacy_reasons_pair=legacy_reasons_pair,
        legacy_scores_pair=legacy_scores_pair,
    )


def make_interval_record(
    *,
    start: int,
    end: int,
    fs: int,
    decision_value: Decision | None = None,
    features: IntervalFeatures | None = None,
    legacy_score: float | None = None,
    reasons: tuple[str, ...] = (),
    score: float | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
    version: str = "v2",
    gap: bool = False,
    legacy_reasons_pair: tuple[str, str] = ("", ""),
    legacy_scores_pair: tuple[float, float] = (0.0, 0.0),
    ppg_baseline_label: str | None = None,
) -> IntervalRecord:
    """Единственный конструктор итоговой записи; разрыв обрабатывается здесь."""
    duration_s = (end - start) / fs
    if gap:
        return IntervalRecord(
            start=start,
            end=end,
            duration_s=duration_s,
            decision=None,
            features=None,
            legacy_score=None,
            reasons=("gap",),
            score=None,
            ppg_requested=False,
            ppg_available=False,
            ppg_influenced=False,
            version=version,
            gap=True,
        )
    return IntervalRecord(
        start=start,
        end=end,
        duration_s=duration_s,
        decision=decision_value,
        features=features,
        legacy_score=legacy_score,
        reasons=reasons,
        score=score,
        ppg_requested=ppg_requested,
        ppg_available=ppg_available,
        ppg_influenced=ppg_influenced,
        version=version,
        gap=False,
        legacy_reasons_pair=legacy_reasons_pair,
        legacy_scores_pair=legacy_scores_pair,
        ppg_baseline_label=ppg_baseline_label,
    )


_FEATURE_CACHE: dict[tuple[Any, ...], FeatureSet] = {}
_FEATURE_STATS: dict[str, int] = {"feature_hit": 0, "feature_miss": 0}


def clear_feature_cache() -> None:
    """Очищает кэш признаков и его счётчики."""
    _FEATURE_CACHE.clear()
    for key in _FEATURE_STATS:
        _FEATURE_STATS[key] = 0


def feature_cache_stats() -> dict[str, int]:
    """Счётчики попаданий и промахов кэша признаков."""
    return dict(_FEATURE_STATS)


def compute_interval_features(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    mode: str,
    config: Mapping[str, Any],
    *,
    other_peaks: np.ndarray | None = None,
    breaks: np.ndarray | Sequence[int] | None = None,
    ppg_ok: bool | None = None,
) -> FeatureSet:
    """Считает признаки один раз; решения по порогу принимаются отдельно."""
    canonical = rejection.resolve_rejection_mode(mode)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    peak_arr = np.asarray(peaks, dtype=int)
    n = len(x_arr)
    break_tuple = _normalize_breaks(breaks, n)
    other_tuple = (
        tuple(int(v) for v in np.asarray(other_peaks, dtype=int))
        if other_peaks is not None and len(other_peaks)
        else ()
    )
    if ppg_ok is None and canonical in ("v2_ppg", "v2_auto"):
        ppg_ok = bool(ppg.ppg_quality_ok(x_arr, fs, dict(config)))
    ppg_flag = bool(ppg_ok) if ppg_ok is not None else False
    cache_key = (
        _array_hash(x_arr),
        tuple(int(v) for v in peak_arr),
        int(fs),
        canonical,
        _config_hash(config),
        other_tuple,
        break_tuple,
        ppg_flag,
    )
    cached = _FEATURE_CACHE.get(cache_key)
    if cached is not None:
        _FEATURE_STATS["feature_hit"] += 1
        return cached
    _FEATURE_STATS["feature_miss"] += 1
    params = rejection_params(dict(config))
    records: list[IntervalFeatureRecord] = []
    if len(peak_arr) < 2:
        result = FeatureSet(mode=canonical, fs=fs, records=(), params=params)
        _FEATURE_CACHE[cache_key] = result
        return result
    if canonical == "legacy":
        # v1 оценивает каждый пик отдельно; сохраняем баллы и причины обоих
        # концов пары, чтобы не запускать оценку повторно при показе.
        values, legacy_reasons = rejection.assess(x_arr, peak_arr, fs, False)
        for i in range(len(peak_arr) - 1):
            start, end = int(peak_arr[i]), int(peak_arr[i + 1])
            valid = _pair_valid(x_arr, start, end, break_tuple)
            if not valid:
                records.append(
                    make_feature_record(
                        start=start,
                        end=end,
                        fs=fs,
                        version="legacy",
                        gap=True,
                    )
                )
                continue
            score = float(min(values[i], values[i + 1]))
            records.append(
                make_feature_record(
                    start=start,
                    end=end,
                    fs=fs,
                    legacy_score=score,
                    score=score,
                    version="legacy",
                    legacy_reasons_pair=(
                        str(legacy_reasons[i]),
                        str(legacy_reasons[i + 1]),
                    ),
                    legacy_scores_pair=(float(values[i]), float(values[i + 1])),
                )
            )
    elif canonical == "no_rejection":
        for i in range(len(peak_arr) - 1):
            start, end = int(peak_arr[i]), int(peak_arr[i + 1])
            valid = _pair_valid(x_arr, start, end, break_tuple)
            records.append(
                make_feature_record(
                    start=start,
                    end=end,
                    fs=fs,
                    base_reasons=("no_rejection",) if valid else ("gap",),
                    version="no_rejection",
                    gap=not valid,
                )
            )
    else:
        results = rejection.assess_intervals_for_mode(
            x_arr,
            peak_arr,
            fs,
            canonical,
            dict(config),
            ppg_ok=ppg_flag,
            other_peaks=(np.asarray(other_tuple, dtype=int) if other_tuple else None),
            breaks=list(break_tuple) if break_tuple else None,
        )
        by_pair = {(int(item.start), int(item.end)): item for item in results}
        baseline_by_pair: dict[tuple[int, int], Any] = {}
        if canonical in ("v2_ppg", "v2_auto"):
            # Сравнение с ЭКГ на тех же пиках нужно для флага ppg_influenced;
            # сам флаг зависит от порога и пересчитывается в decide_intervals.
            baseline = rejection.assess_intervals_for_mode(
                x_arr,
                peak_arr,
                fs,
                "v2_ecg",
                dict(config),
                ppg_ok=False,
                other_peaks=(
                    np.asarray(other_tuple, dtype=int) if other_tuple else None
                ),
                breaks=list(break_tuple) if break_tuple else None,
            )
            baseline_by_pair = {
                (int(item.start), int(item.end)): item for item in baseline
            }
        for i in range(len(peak_arr) - 1):
            start, end = int(peak_arr[i]), int(peak_arr[i + 1])
            item = by_pair.get((start, end))
            if item is None:
                records.append(
                    make_feature_record(
                        start=start,
                        end=end,
                        fs=fs,
                        version="v2",
                        gap=True,
                    )
                )
                continue
            base_reasons = decision.threshold_independent_reasons(item.decision.reasons)
            baseline_item = baseline_by_pair.get((start, end))
            baseline_reasons: tuple[str, ...] = ()
            baseline_score: float | None = None
            if baseline_item is not None:
                baseline_reasons = decision.threshold_independent_reasons(
                    baseline_item.decision.reasons
                )
                baseline_score = baseline_item.decision.score
            records.append(
                make_feature_record(
                    start=start,
                    end=end,
                    fs=fs,
                    features=item.features,
                    legacy_score=item.legacy_score,
                    base_reasons=base_reasons,
                    score=item.decision.score,
                    ppg_requested=bool(item.ppg_requested),
                    ppg_available=bool(item.ppg_available),
                    ppg_influenced=bool(item.ppg_influenced),
                    version=str(item.version),
                    baseline_base_reasons=baseline_reasons,
                    baseline_score=baseline_score,
                )
            )
    result = FeatureSet(mode=canonical, fs=fs, records=tuple(records), params=params)
    if len(_FEATURE_CACHE) > 64:
        _FEATURE_CACHE.clear()
    _FEATURE_CACHE[cache_key] = result
    return result


def decide_intervals(
    feature_set: FeatureSet,
    mode: str,
    threshold: float,
    config: Mapping[str, Any],
) -> list[IntervalRecord]:
    """Пересчитывает только решения по уже посчитанным признакам."""
    canonical = rejection.resolve_rejection_mode(mode)
    params = rejection_params(dict(config))
    out: list[IntervalRecord] = []
    for item in feature_set.records:
        if item.gap:
            out.append(
                make_interval_record(
                    start=item.start,
                    end=item.end,
                    fs=feature_set.fs,
                    version=item.version,
                    gap=True,
                )
            )
            continue
        if canonical == "legacy":
            dec = decision.decide_for_mode(
                (),
                item.score,
                params,
                mode="legacy",
                threshold=float(threshold),
            )
            out.append(
                make_interval_record(
                    start=item.start,
                    end=item.end,
                    fs=feature_set.fs,
                    decision_value=dec,
                    features=item.features,
                    legacy_score=item.legacy_score,
                    reasons=dec.reasons,
                    score=dec.score,
                    version="legacy",
                    legacy_reasons_pair=item.legacy_reasons_pair,
                    legacy_scores_pair=item.legacy_scores_pair,
                )
            )
            continue
        if canonical == "no_rejection":
            dec = decision.decide_for_mode((), None, params, mode="no_rejection")
            out.append(
                make_interval_record(
                    start=item.start,
                    end=item.end,
                    fs=feature_set.fs,
                    decision_value=dec,
                    features=item.features,
                    legacy_score=item.legacy_score,
                    reasons=dec.reasons,
                    score=dec.score,
                    version="no_rejection",
                )
            )
            continue
        dec = decision.decide_for_mode(
            item.base_reasons,
            item.score,
            params,
            mode=canonical,
            threshold=float(threshold),
            ppg_requested=item.ppg_requested,
            ppg_available=item.ppg_available,
            version=item.version,
        )
        # Флаг ppg_influenced зависит от порога: сравниваем с v2_ecg на тех же
        # пиках и том же текущем пороге и обновляем его в обе стороны.
        influenced = False
        ppg_baseline_label: str | None = None
        if canonical in ("v2_ppg", "v2_auto") and item.ppg_available:
            baseline_dec = decision.decide_for_mode(
                item.baseline_base_reasons,
                item.baseline_score,
                params,
                mode="v2_ecg",
                threshold=float(threshold),
                ppg_requested=False,
                ppg_available=False,
                ppg_influenced=False,
                version="v2",
            )
            influenced = baseline_dec.label != dec.label
            ppg_baseline_label = str(baseline_dec.label)
        dec = replace(dec, ppg_influenced=influenced)
        out.append(
            make_interval_record(
                start=item.start,
                end=item.end,
                fs=feature_set.fs,
                decision_value=dec,
                features=item.features,
                legacy_score=item.legacy_score,
                reasons=dec.reasons,
                score=dec.score,
                ppg_requested=item.ppg_requested,
                ppg_available=item.ppg_available,
                ppg_influenced=influenced,
                version=item.version,
                ppg_baseline_label=ppg_baseline_label,
            )
        )
    return out


def counts_from_records(records: Sequence[IntervalRecord]) -> dict[str, int]:
    """Счётчики accept/review/reject и отдельно разрывы."""
    decisions = [r.decision for r in records if not r.gap and r.decision is not None]
    counts = decision.decision_counts(decisions)
    gaps = sum(1 for r in records if r.gap)
    counts["gaps"] = gaps
    decision.assert_partition(counts)
    return counts


def metrics_from_records(
    records: Sequence[IntervalRecord],
    peaks: np.ndarray,
    reference: np.ndarray | None,
    fs: int,
    *,
    complete: bool = True,
    tolerance_ms: float = 100.0,
) -> dict[str, Any] | None:
    """Метрики относительно эталона на переданном срезе; без эталона — None.

    ``complete=True`` означает, что эталон внутри среза полон и метрика
    ``wrong`` оценивается; для видимого среза приложения он выставляется
    только когда весь эталон записи попадает в срез.
    """
    if reference is None:
        return None
    peak_arr = np.asarray(peaks, dtype=int)
    ref_arr = np.asarray(reference, dtype=int)
    peak_index = {int(p): i for i, p in enumerate(peak_arr)}
    ix: list[int] = []
    rr: list[float] = []
    keep: list[bool] = []
    review: list[bool] = []
    reject: list[bool] = []
    for record in records:
        if record.gap or record.decision is None:
            continue
        idx = peak_index.get(int(record.start))
        if idx is None or idx + 1 >= len(peak_arr):
            continue
        if int(peak_arr[idx + 1]) != int(record.end):
            continue
        ix.append(idx)
        rr.append(1000.0 * (record.end - record.start) / fs)
        label = str(record.decision.label)
        keep.append(label == "accept")
        review.append(label == "review")
        reject.append(label == "reject")
    if not ix:
        counts = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "proposed": 0,
            "issued": 0,
            "matched": 0,
            "reference": max(0, len(ref_arr) - 1),
            "absolute_ms": 0.0,
            "bad": 0,
            "unmatched_accepted": 0,
            "review": 0,
            "reject": 0,
            "breaks": 0,
            "complete": bool(complete),
        }
        return {
            "counts": counts,
            "metrics": metrics_from_counts(counts),
            "stages": {},
        }
    stages = {
        "main": {
            "keep": np.asarray(keep, dtype=bool),
            "review": np.asarray(review, dtype=bool),
            "reject": np.asarray(reject, dtype=bool),
        }
    }
    result = evaluate_many_stages(
        ref_arr,
        peak_arr,
        fs,
        np.asarray(ix, dtype=int),
        np.asarray(rr, dtype=float),
        stages,
        complete=complete,
        tolerance_ms=tolerance_ms,
        breaks=0,
    )
    stage = result["stages"]["main"]
    return {
        "counts": stage["counts"],
        "metrics": stage["metrics"],
        "stages": result["stages"],
        "peaks": result["peaks"],
    }
