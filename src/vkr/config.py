"""Загрузка, проверка и хеширование конфигурации с единицами измерения."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# Единицы величин, которые задаются в configs/base.json.
UNITS: dict[str, str] = {
    "rates": "Гц",
    "seconds": "с",
    "bands": "Гц",
    "hf": "Гц",
    "tolerance_ms": "мс",
    "context_s": "с",
    "flat": "доля",
    "rail": "доля",
    "drift": "доля",
    "high": "доля",
    "similarity": "доля",
    "threshold": "доля",
    "levels": "доля",
}

REQUIRED_KEYS = {
    "seed",
    "pilot",
    "development",
    "channels",
    "rates",
    "seconds",
    "bands",
    "hf",
    "flat",
    "rail",
    "drift",
    "high",
    "similarity",
    "threshold",
    "tolerance_ms",
    "levels",
    "sources",
    "context_s",
}


REJECTION_MODES = (
    "no_rejection",
    "legacy",
    "v2_ecg",
    "v2_ppg",
    "v2_auto",
    "v2",
)
PPG_MODES = ("off", "on", "auto")
REJECTION_V2_NUMERIC = (
    "accept_threshold",
    "reject_threshold",
    "flat_min_s",
    "flat_min_fraction",
    "near_constant_window_s",
    "near_constant_rel",
    "near_constant_min_s",
    "low_variability_window_s",
    "low_variability_rel",
    "low_variability_min_s",
    "saturation_fraction",
    "saturation_min_s",
    "neighbor_k",
    "min_neighbors",
    "near_double_low",
    "near_double_high",
    "short_rr_ratio",
    "short_pair_tolerance",
    "long_rr_min_s",
    "candidate_prominence_rel",
    "candidate_min_distance_s",
    "candidate_min_score",
    "candidate_shape_min",
    "candidate_match_tol_s",
    "extra_peak_shape_threshold",
    "extra_peak_short_ratio",
    "ppg_min_prominence_rel",
    "ppg_min_distance_s",
    "ppg_delay_min_s",
    "ppg_delay_max_s",
    "ppg_delay_tolerance_s",
    "ppg_min_beats",
    "ppg_min_assigned_fraction",
    "ppg_min_delay_consistency",
    "ppg_max_delay_mad_s",
    "legacy_radius_s",
    "edge_margin_s",
)
REJECTION_V2_BANDS = ("candidate_band", "ppg_band")


def _validate_rejection_v2(section: Any) -> None:
    if not isinstance(section, dict):
        raise ValueError("rejection_v2 должен быть JSON-объектом")
    for key in ("accept_threshold", "reject_threshold"):
        if key not in section:
            raise ValueError(f"rejection_v2: нет поля {key}")
        if not _number(section[key]) or not 0 < section[key] < 1:
            raise ValueError(f"rejection_v2.{key}: доля должна быть в интервале (0, 1)")
    if float(section["accept_threshold"]) < float(section["reject_threshold"]):
        raise ValueError(
            "rejection_v2: accept_threshold должен быть не меньше reject_threshold"
        )
    for key in REJECTION_V2_NUMERIC:
        if key in section and not _number(section[key]):
            raise ValueError(f"rejection_v2.{key}: ожидается число")
    for key in REJECTION_V2_BANDS:
        if key in section:
            band = section[key]
            if (
                not isinstance(band, list)
                or len(band) != 2
                or not all(_number(v) for v in band)
                or not 0 < band[0] < band[1]
            ):
                raise ValueError(
                    f"rejection_v2.{key}: нужна полоса [lo, hi] с 0 < lo < hi"
                )


def _validate_protocol(protocol: Any) -> None:
    if not isinstance(protocol, dict):
        raise ValueError("protocol должен быть JSON-объектом")
    for key in ("min_coverage_variants", "tie_break", "split", "seed"):
        if key not in protocol:
            raise ValueError(f"protocol: нет поля {key}")
    variants = protocol["min_coverage_variants"]
    if (
        not isinstance(variants, list)
        or not variants
        or not all(_number(v) and 0 < v <= 1 for v in variants)
    ):
        raise ValueError(
            "protocol.min_coverage_variants: нужен непустой список долей в (0, 1]"
        )
    if "min_coverage_default" in protocol:
        default = protocol["min_coverage_default"]
        if not _number(default) or default not in variants:
            raise ValueError(
                "protocol.min_coverage_default должен входить в min_coverage_variants"
            )
    tie_break = protocol["tie_break"]
    if (
        not isinstance(tie_break, list)
        or not tie_break
        or not all(isinstance(v, str) and v for v in tie_break)
    ):
        raise ValueError("protocol.tie_break: нужен непустой список строк")
    if not isinstance(protocol["split"], dict) or not protocol["split"]:
        raise ValueError("protocol.split: нужен непустой JSON-объект")
    if not isinstance(protocol["seed"], int) or isinstance(protocol["seed"], bool):
        raise ValueError("protocol.seed должен быть целым числом")


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_config(c: dict[str, Any]) -> dict[str, Any]:
    """Проверяет состав и диапазоны параметров; возвращает тот же словарь."""
    if not isinstance(c, dict):
        raise ValueError("Конфигурация должна быть JSON-объектом")
    missing = sorted(REQUIRED_KEYS - c.keys())
    if missing:
        raise ValueError(f"В конфигурации нет полей: {', '.join(missing)}")
    if not isinstance(c["seed"], int) or isinstance(c["seed"], bool):
        raise ValueError("seed должен быть целым числом")
    if not isinstance(c["pilot"], str) or not c["pilot"]:
        raise ValueError("pilot должен быть непустой строкой")
    if not isinstance(c["development"], str) or not c["development"]:
        raise ValueError("development должен быть непустой строкой")
    channels = c["channels"]
    if (
        not isinstance(channels, list)
        or len(channels) != 2
        or len(set(channels)) != 2
        or not all(isinstance(v, str) and v for v in channels)
    ):
        raise ValueError("channels: нужны два различных непустых имени канала")
    rates = c["rates"]
    if (
        not isinstance(rates, list)
        or not rates
        or not all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in rates
        )
    ):
        raise ValueError("rates: нужны положительные частоты дискретизации, Гц")
    min_rate = min(rates)
    if not _number(c["seconds"]) or c["seconds"] < 5:
        raise ValueError("seconds: длительность окна должна быть не меньше 5 с")
    bands = c["bands"]
    if (
        not isinstance(bands, list)
        or len(bands) != 2
        or any(
            not isinstance(band, list)
            or len(band) != 2
            or not all(_number(v) for v in band)
            or not 0 < band[0] < band[1] < min_rate / 2
            for band in bands
        )
    ):
        raise ValueError(
            "bands: нужны две полосы [lo, hi] в Гц с 0 < lo < hi < min(rates)/2"
        )
    hf = c["hf"]
    if (
        not isinstance(hf, list)
        or len(hf) != 2
        or not all(_number(v) and 0 < v < min_rate / 2 for v in hf)
    ):
        raise ValueError("hf: нужны две границы в Гц с 0 < hf < min(rates)/2")
    for key in ("flat", "rail", "drift", "high", "similarity"):
        if not _number(c[key]) or not 0 < c[key] < 1:
            raise ValueError(f"{key}: доля должна быть в интервале (0, 1)")
    if not _number(c["threshold"]) or not 0 < c["threshold"] < 1:
        raise ValueError("threshold: доля должна быть в интервале (0, 1)")
    levels = c["levels"]
    if (
        not isinstance(levels, list)
        or not levels
        or not all(_number(v) and 0 < v < 1 for v in levels)
    ):
        raise ValueError("levels: нужен непустой список долей в интервале (0, 1)")
    if (
        not isinstance(c["sources"], int)
        or isinstance(c["sources"], bool)
        or c["sources"] < 1
    ):
        raise ValueError("sources: число источников должно быть >= 1")
    if not _number(c["context_s"]) or c["context_s"] < 1:
        raise ValueError("context_s: контекст должен быть не меньше 1 с")
    if not _number(c["tolerance_ms"]) or not 0 < c["tolerance_ms"] < 500:
        raise ValueError("tolerance_ms: допуск должен быть в интервале (0, 500) мс")
    if "rejection_v2" in c:
        _validate_rejection_v2(c["rejection_v2"])
    if "rejection_mode" in c:
        if c["rejection_mode"] not in REJECTION_MODES:
            raise ValueError("rejection_mode: допустимы " + ", ".join(REJECTION_MODES))
    if "ppg_mode" in c:
        if c["ppg_mode"] not in PPG_MODES:
            raise ValueError("ppg_mode: допустимы " + ", ".join(PPG_MODES))
    if "threshold_grid" in c:
        grid = c["threshold_grid"]
        if (
            not isinstance(grid, list)
            or not grid
            or not all(_number(v) and 0 < v < 1 for v in grid)
            or any(float(grid[i]) >= float(grid[i + 1]) for i in range(len(grid) - 1))
        ):
            raise ValueError(
                "threshold_grid: нужен возрастающий список долей в интервале (0, 1)"
            )
    if "detectors" in c:
        detectors = c["detectors"]
        if (
            not isinstance(detectors, list)
            or not detectors
            or not all(isinstance(v, str) and v for v in detectors)
        ):
            raise ValueError("detectors: нужен непустой список имён детекторов")
    if "protocol" in c:
        _validate_protocol(c["protocol"])
    return c


def load_config(path: Path | str) -> dict[str, Any]:
    """Читает JSON-конфигурацию и проверяет её."""
    p = Path(path)
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Некорректный JSON в {p}: {exc}") from exc
    return validate_config(data)


def config_hash(c: dict[str, Any]) -> str:
    """Канонический SHA-256 конфигурации (ключи отсортированы)."""
    payload = json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
