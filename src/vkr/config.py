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
