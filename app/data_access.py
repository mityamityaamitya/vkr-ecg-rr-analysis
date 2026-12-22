"""Доступ к данным и подготовка входа для расчёта приложения.

Модуль не содержит виджетов Streamlit. Все решения принимаются функциями
``vkr.*``; здесь каталог записей, конфигурация, чтение фрагмента с контекстом,
кэширование помехи и детекции, подготовка ``AnalysisInput`` для обычного и
сохранённого случая и вызов единого ``app.analysis.analyze``. Модели признаков
и решений реэкспортируются из ``app.intervals`` для совместимости.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from app.analysis import AnalysisInput, AnalysisResult, analyze
from app.intervals import (
    FeatureSet,
    IntervalFeatureRecord,
    IntervalRecord,
    _array_hash,
    _config_hash,
    clear_feature_cache,
    compute_interval_features,
    counts_from_records,
    decide_intervals,
    default_threshold,
    feature_cache_stats,
    metrics_from_records,
)
from vkr import data as data_mod
from vkr import detection, noise, rejection
from vkr.next_eval import make_regular_ecg
from vkr.review import load_signals, load_windows
from vkr.review_session import sample_to_time, time_to_sample

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = CODE_ROOT.parent / "data"
FROZEN_RUN_DIR = CODE_ROOT / "results/next/20261221-audit"
FROZEN_CONFIG_PATH = FROZEN_RUN_DIR / "frozen_config.json"
FROZEN_PARAMS_PATH = FROZEN_RUN_DIR / "frozen_params.json"
FROZEN_MANIFEST_PATH = FROZEN_RUN_DIR / "manifest.json"
NEXT_CONFIG_PATH = CODE_ROOT / "configs/next.json"
MANUAL_REVIEW_DIR = CODE_ROOT / "results/next/20261221-manual-review"
DEMO_RUN_DIR = CODE_ROOT / "results/next/20261221-demo-review"
BLIND_DIR = MANUAL_REVIEW_DIR / "blind"
PRIVATE_DIR = MANUAL_REVIEW_DIR / "private"
REVIEWERS_DIR = MANUAL_REVIEW_DIR / "reviewers"
APNEA_DIR = DATA_ROOT / "apnea-ecg"
MIMIC_DIR = DATA_ROOT / "mimic3wdb-matched"
APNEA_TABLES_DIR = FROZEN_RUN_DIR / "apnea"
REPRO_TABLES_DIR = FROZEN_RUN_DIR / "repro"

REJECTION_MODES = ("no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto")
DETECTORS = ("neurokit", "xqrs")
NOISE_KINDS = ("none", "control", "contact", "motion", "breathing", "weak")
NOISE_VARIANTS: dict[str, tuple[str, ...]] = {
    "none": ("control",),
    "control": ("control",),
    "contact": ("dropout", "flat", "near_constant", "saturation", "step", "partial"),
    "motion": ("center", "early", "late", "high_freq", "long_burst", "edge"),
    "breathing": ("base", "fast", "phase"),
    "weak": ("attenuation", "snr"),
}
NOISE_CHANNELS = ("ecg", "ppg", "both")
NOISE_LEVELS = (0.25, 0.55, 0.85)
QUICK_JUMPS = ("3346682_0003", "3034224_0060", "x30", "x02")
ECG_LEAD_PRIORITY = ("II", "I", "V", "MCL", "AVR", "AVL", "AVF", "III")
PPG_CHANNEL_NAMES = ("PLETH",)

__all__ = [
    "CODE_ROOT",
    "DATA_ROOT",
    "FROZEN_RUN_DIR",
    "FROZEN_CONFIG_PATH",
    "FROZEN_PARAMS_PATH",
    "FROZEN_MANIFEST_PATH",
    "NEXT_CONFIG_PATH",
    "MANUAL_REVIEW_DIR",
    "DEMO_RUN_DIR",
    "BLIND_DIR",
    "PRIVATE_DIR",
    "REVIEWERS_DIR",
    "resolve_run_dir",
    "blind_dir",
    "private_dir",
    "reviewers_dir",
    "APNEA_DIR",
    "MIMIC_DIR",
    "APNEA_TABLES_DIR",
    "REPRO_TABLES_DIR",
    "REJECTION_MODES",
    "DETECTORS",
    "NOISE_KINDS",
    "NOISE_VARIANTS",
    "NOISE_CHANNELS",
    "NOISE_LEVELS",
    "QUICK_JUMPS",
    "ECG_LEAD_PRIORITY",
    "PPG_CHANNEL_NAMES",
    "RecordSpec",
    "RecordGroup",
    "IntervalFeatureRecord",
    "FeatureSet",
    "IntervalRecord",
    "SignalState",
    "frozen_config_status",
    "working_config",
    "default_threshold",
    "default_detector",
    "context_s",
    "list_record_groups",
    "find_record",
    "quick_jump_target",
    "control_case_summary",
    "x02_whole_record_summary",
    "load_signal_slice",
    "reference_peaks",
    "apply_noise",
    "compute_interval_features",
    "decide_intervals",
    "counts_from_records",
    "metrics_from_records",
    "compute_signal_state",
    "clear_caches",
    "cache_stats",
    "load_blind_windows",
    "load_blind_signals",
    "load_blind_instruction",
    "sample_to_time",
    "time_to_sample",
]


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path} должен содержать JSON-объект")
    return payload


def _fallback_config() -> dict[str, Any]:
    return {
        "seed": 20261219,
        "context_s": 5,
        "threshold": 0.65,
        "levels": [0.25, 0.55, 0.85],
        "rejection_mode": "v2_ecg",
        "ppg_mode": "off",
        "primary_detector": "neurokit",
        "detectors": ["xqrs", "neurokit"],
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
        "noise_v2": {},
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(CODE_ROOT))
    except ValueError:
        return str(path)


def _demo_config_fallback(reason_prefix: str) -> dict[str, Any]:
    """Демонстрационная конфигурация при отсутствии/ошибке frozen_config."""
    result: dict[str, Any] = {
        "ok": False,
        "reason": None,
        "config": None,
        "source": None,
        "frozen": False,
    }
    if NEXT_CONFIG_PATH.exists():
        try:
            result["config"] = _load_json(NEXT_CONFIG_PATH)
            result["source"] = "configs/next.json"
            result["reason"] = (
                f"{reason_prefix}; используются демонстрационные настройки из "
                "configs/next.json (не зафиксированная рабочая конфигурация)"
            )
            return result
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            reason_prefix = (
                f"{reason_prefix}; не удалось прочитать configs/next.json: {exc}"
            )
    result["config"] = _fallback_config()
    result["source"] = "встроенные значения"
    result["reason"] = (
        f"{reason_prefix}; используются встроенные значения "
        "(демонстрационные настройки, не зафиксированная рабочая конфигурация)"
    )
    return result


@lru_cache(maxsize=1)
def _review_evaluate_module() -> Any | None:
    """Загружает scripts/review_evaluate.py для общей проверки frozen-прогона."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "review_evaluate.py"
    if not path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("vkr_review_evaluate", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except ImportError, OSError, AttributeError, ValueError, SyntaxError:
        return None


def frozen_config_status() -> dict[str, Any]:
    """Проверяет замороженную конфигурацию и возвращает её статус.

    Использует ту же проверку, что ``scripts/review_evaluate.py:
    validate_frozen_run``: сверяет frozen_config.json с frozen_params.json,
    манифестом, configs/next.json и протоколом (SHA-256, selected,
    rejection_v2, seed, detectors и др.). Если проверка не прошла,
    возвращается ``ok=False`` с причиной и реальным источником
    демонстрационных настроек (``configs/next.json`` или встроенные
    значения). Итоговая оценка по реальным меткам при этом должна быть
    отключена.
    """
    if not FROZEN_CONFIG_PATH.exists():
        return _demo_config_fallback(f"нет файла {_display_path(FROZEN_CONFIG_PATH)}")
    module = _review_evaluate_module()
    if module is None:
        return _demo_config_fallback(
            "не удалось загрузить проверку frozen-конфигурации "
            "(scripts/review_evaluate.py)"
        )
    run_dir = FROZEN_CONFIG_PATH.parent
    validation = module.validate_frozen_run(run_dir)
    if not validation.get("ok"):
        reason = validation.get("reason") or "неизвестная ошибка проверки"
        return _demo_config_fallback(f"frozen_config.json не прошёл проверку: {reason}")
    config = validation.get("frozen_config")
    if not isinstance(config, dict):
        return _demo_config_fallback(
            "frozen_config.json не прошёл проверку: нет конфигурации"
        )
    return {
        "ok": True,
        "reason": None,
        "config": config,
        "source": "frozen_config.json",
        "frozen": True,
    }


def working_config() -> dict[str, Any]:
    """Рабочая конфигурация (frozen_config.json или резервная)."""
    status = frozen_config_status()
    config = status.get("config")
    if isinstance(config, dict):
        return config
    return _fallback_config()


def default_detector(config: Mapping[str, Any]) -> str:
    value = str(config.get("primary_detector", "neurokit"))
    return value if value in DETECTORS else "neurokit"


def context_s(config: Mapping[str, Any]) -> float:
    try:
        return float(config.get("context_s", 5))
    except TypeError, ValueError:
        return 5.0


@dataclass(frozen=True)
class RecordSpec:
    """Описание записи или сегмента для режима «Разбор сигнала»."""

    id: str
    kind: str
    title: str
    fs: int
    n_samples: int
    path: Path | None = None
    segment: str = ""
    record: str = ""
    segment_offset: int = 0
    channels: tuple[str, ...] = ("ECG",)
    ecg_channel: str | None = "ECG"
    ppg_channel: str | None = None
    synthetic_id: str = ""
    reference_source: str = "none"
    default_start_s: float = 0.0
    default_end_s: float = 30.0
    notes: str = ""

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs if self.fs > 0 else 0.0

    @property
    def has_ecg(self) -> bool:
        return self.ecg_channel is not None

    @property
    def has_ppg(self) -> bool:
        return self.ppg_channel is not None

    @property
    def ecg_index(self) -> int | None:
        if self.ecg_channel is None:
            return None
        try:
            return self.channels.index(self.ecg_channel)
        except ValueError:
            return 0 if self.channels else None

    @property
    def ppg_index(self) -> int | None:
        if self.ppg_channel is None:
            return None
        try:
            return self.channels.index(self.ppg_channel)
        except ValueError:
            return None


@dataclass(frozen=True)
class RecordGroup:
    """Группа записей: запись MIMIC с сегментами или отдельная запись."""

    id: str
    title: str
    kind: str
    segments: tuple[RecordSpec, ...]


def _synthetic_specs() -> tuple[RecordGroup, ...]:
    return (
        RecordGroup(
            id="synthetic:deleted_peak",
            title="Синтетика: пропуск пика (800→1600 мс)",
            kind="synthetic",
            segments=(
                RecordSpec(
                    id="synthetic:deleted_peak",
                    kind="synthetic",
                    title="Синтетика: пропуск пика (800→1600 мс)",
                    fs=100,
                    n_samples=3000,
                    channels=("ECG",),
                    synthetic_id="deleted_peak",
                    reference_source="known_synthetic",
                    default_start_s=6.5,
                    default_end_s=10.5,
                    notes="artificial(100, 30), удалён пик 10; эталон известен",
                ),
            ),
        ),
        RecordGroup(
            id="synthetic:three_pulses",
            title="Синтетика: три импульса (600→1200 мс)",
            kind="synthetic",
            segments=(
                RecordSpec(
                    id="synthetic:three_pulses",
                    kind="synthetic",
                    title="Синтетика: три импульса (600→1200 мс)",
                    fs=100,
                    n_samples=200,
                    channels=("ECG",),
                    synthetic_id="three_pulses",
                    reference_source="known_synthetic",
                    default_start_s=0.0,
                    default_end_s=2.0,
                    notes="три гауссовых импульса 0.4/1.0/1.6 с; переданы крайние",
                ),
            ),
        ),
        RecordGroup(
            id="synthetic:regular",
            title="Синтетика: ровный ритм 75 уд/мин",
            kind="synthetic",
            segments=(
                RecordSpec(
                    id="synthetic:regular",
                    kind="synthetic",
                    title="Синтетика: ровный ритм 75 уд/мин",
                    fs=100,
                    n_samples=3000,
                    channels=("ECG",),
                    synthetic_id="regular",
                    reference_source="known_synthetic",
                    default_start_s=0.0,
                    default_end_s=30.0,
                    notes="make_regular_ecg(100, 30, 75)",
                ),
            ),
        ),
    )


def _apnea_groups(apnea_dir: Path) -> tuple[RecordGroup, ...]:
    if not apnea_dir.is_dir():
        return ()
    groups: list[RecordGroup] = []
    for hea in sorted(apnea_dir.glob("*.hea")):
        name = hea.stem
        if name.endswith("r"):
            continue
        dat = hea.with_suffix(".dat")
        if not dat.exists():
            continue
        try:
            fs, n_samples, channels_info = data_mod.header(hea.with_suffix(""))
        except OSError, ValueError:
            continue
        channels = tuple(str(item[-1]) for item in channels_info) or ("ECG",)
        spec = RecordSpec(
            id=f"apnea:{name}",
            kind="apnea",
            title=f"Apnea-ECG: {name}",
            fs=int(fs),
            n_samples=int(n_samples),
            path=hea.with_suffix(""),
            record=name,
            channels=channels,
            ecg_channel=channels[0] if channels else None,
            ppg_channel=None,
            reference_source="machine_n",
            default_start_s=0.0,
            default_end_s=min(30.0, n_samples / fs if fs else 30.0),
            notes="машинные метки N (Apnea-ECG), не экспертные",
        )
        groups.append(
            RecordGroup(
                id=f"apnea:{name}",
                title=f"Apnea-ECG: {name}",
                kind="apnea",
                segments=(spec,),
            )
        )
    return tuple(groups)


def _select_mimic_channels(
    available: Sequence[str],
) -> tuple[str | None, str | None]:
    """Выбирает ЭКГ-отведение по названию и отдельно PLETH как PPG."""
    ecg = next((name for name in ECG_LEAD_PRIORITY if name in available), None)
    ppg = next((name for name in PPG_CHANNEL_NAMES if name in available), None)
    return ecg, ppg


def _mimic_groups(mimic_dir: Path) -> tuple[RecordGroup, ...]:
    if not mimic_dir.is_dir():
        return ()
    groups: list[RecordGroup] = []
    for master in sorted(mimic_dir.glob("p*/p*/p*-*.hea")):
        try:
            lines = [
                line.split()
                for line in master.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            ]
        except OSError:
            continue
        if not lines:
            continue
        record = lines[0][0].split("/")[0] if lines[0] else master.stem
        segments: list[RecordSpec] = []
        offset = 0
        for parts in lines[1:]:
            if len(parts) < 2:
                continue
            seg_id = parts[0]
            try:
                length = int(parts[1])
            except ValueError:
                continue
            segment_offset = offset
            offset += max(0, length)
            if length <= 0 or seg_id == "~":
                continue
            seg_path = master.parent / seg_id
            if not (
                seg_path.with_suffix(".hea").exists()
                and seg_path.with_suffix(".dat").exists()
            ):
                continue
            try:
                fs, n_samples, channels_info = data_mod.header(seg_path)
            except OSError, ValueError:
                continue
            available = [str(item[-1]) for item in channels_info]
            ecg_channel, ppg_channel = _select_mimic_channels(available)
            channel_list: list[str] = []
            if ecg_channel is not None:
                channel_list.append(ecg_channel)
            if ppg_channel is not None:
                channel_list.append(ppg_channel)
            if not channel_list:
                continue
            channels = tuple(channel_list)
            segments.append(
                RecordSpec(
                    id=f"mimic:{record}:{seg_id}",
                    kind="mimic",
                    title=f"MIMIC: {record} / {seg_id}",
                    fs=int(fs),
                    n_samples=int(n_samples),
                    path=seg_path,
                    segment=seg_id,
                    record=record,
                    segment_offset=segment_offset,
                    channels=channels,
                    ecg_channel=ecg_channel,
                    ppg_channel=ppg_channel,
                    reference_source="none",
                    default_start_s=0.0,
                    default_end_s=min(30.0, n_samples / fs if fs else 30.0),
                    notes="эталон отсутствует; только счётчики и сравнение с собой",
                )
            )
        if segments:
            groups.append(
                RecordGroup(
                    id=f"mimic:{record}",
                    title=f"MIMIC: {record}",
                    kind="mimic",
                    segments=tuple(segments),
                )
            )
    return tuple(groups)


@lru_cache(maxsize=4)
def _list_record_groups_cached(
    apnea_dir_str: str, mimic_dir_str: str
) -> tuple[RecordGroup, ...]:
    return (
        *_synthetic_specs(),
        *_apnea_groups(Path(apnea_dir_str)),
        *_mimic_groups(Path(mimic_dir_str)),
    )


def list_record_groups() -> tuple[RecordGroup, ...]:
    """Список доступных записей и примеров (без blind-окон)."""
    return _list_record_groups_cached(str(APNEA_DIR), str(MIMIC_DIR))


def find_record(group_id: str, segment_id: str | None = None) -> RecordSpec | None:
    for group in list_record_groups():
        if group.id != group_id:
            continue
        if segment_id is None:
            return group.segments[0]
        for spec in group.segments:
            if spec.id == segment_id or spec.segment == segment_id:
                return spec
    return None


def find_record_by_segment(segment: str) -> tuple[RecordGroup, RecordSpec] | None:
    for group in list_record_groups():
        for spec in group.segments:
            if spec.segment == segment or spec.record == segment:
                return group, spec
    return None


def _repro_case(name: str) -> dict[str, Any] | None:
    path = REPRO_TABLES_DIR / "summary.csv"
    if not path.exists():
        return None
    try:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        return None
    for row in rows:
        if row.get("case") == name:
            return dict(row)
    return None


def control_case_summary(name: str) -> dict[str, Any] | None:
    """Сохранённые параметры контрольного случая из repro/summary.csv."""
    row = _repro_case(name)
    if row is None or row.get("kind") != "long_record":
        return None
    try:
        duration_s = float(row["duration_s"])
        start = int(row["start"])
        end = int(row["end"])
        fs = int(row["fs"])
    except KeyError, TypeError, ValueError:
        return None
    decision = (
        row.get("v2_decision") or row.get("new_decision") or row.get("decision") or ""
    )
    reasons_raw = row.get("v2_reasons") or row.get("new_reasons") or ""
    score_raw = row.get("v2_score") or row.get("new_score")
    try:
        score = float(score_raw) if score_raw not in (None, "") else None
    except TypeError, ValueError:
        score = None
    legacy_raw = row.get("legacy_score") or row.get("v2_legacy_score")
    try:
        legacy_score = float(legacy_raw) if legacy_raw not in (None, "") else None
    except TypeError, ValueError:
        legacy_score = None
    return {
        "name": name,
        "method": str(row.get("method", "")),
        "fs": fs,
        "start": start,
        "end": end,
        "duration_s": duration_s,
        "decision": decision,
        "reasons": tuple(item for item in reasons_raw.split("|") if item),
        "score": score,
        "legacy_score": legacy_score,
        "legacy_decision": row.get("decision"),
        "flat_s": row.get("flat_s"),
    }


def quick_jump_target(name: str) -> dict[str, Any]:
    """Параметры быстрого перехода к записи или понятное сообщение."""
    if name == "x02":
        found = find_record_by_segment("x02")
        if found is None:
            return {
                "available": False,
                "name": name,
                "message": (
                    "Запись x02 не найдена: нет файлов в data/apnea-ecg. "
                    "Проверьте локальные данные."
                ),
            }
        group, spec = found
        return {
            "available": True,
            "name": name,
            "group_id": group.id,
            "segment_id": spec.id,
            "start_s": 0.0,
            "end_s": min(30.0, spec.duration_s),
            "detector": default_detector(working_config()),
            "control_case": None,
            "control_case_summary": None,
            "message": "Открыт видимый участок x02 (0–30 с); числа для всей записи — ниже.",
        }
    found = find_record_by_segment(name)
    if found is None:
        return {
            "available": False,
            "name": name,
            "message": (
                f"Запись {name} не найдена в локальных данных "
                "(data/mimic3wdb-matched или data/apnea-ecg)."
            ),
        }
    group, spec = found
    start_s = 0.0
    end_s = min(30.0, spec.duration_s)
    detector: str | None = None
    case = _repro_case(name)
    if case is not None:
        try:
            fs = int(case["fs"])
            start_sample = int(case["start"]) - spec.segment_offset
            end_sample = int(case["end"]) - spec.segment_offset
            margin = 5.0
            start_s = max(0.0, start_sample / fs - margin)
            end_s = min(spec.duration_s, end_sample / fs + margin)
            method = str(case.get("method", ""))
            if method in DETECTORS:
                detector = method
        except KeyError, TypeError, ValueError, ZeroDivisionError:
            pass
    control = control_case_summary(name)
    message = f"Открыт быстрый переход: {name}."
    if control is not None:
        message = (
            f"Контрольный случай {name}: сохранённый поток пиков "
            f"({control['method']}), проблемный RR {control['duration_s']:.3f} с, "
            f"решение {control['decision']} (v2_ecg)."
        )
    return {
        "available": True,
        "name": name,
        "group_id": group.id,
        "segment_id": spec.id,
        "start_s": start_s,
        "end_s": end_s,
        "detector": detector,
        "control_case": name if control is not None else None,
        "control_case_summary": control,
        "message": message,
    }


def x02_whole_record_summary() -> dict[str, Any] | None:
    """Числа для всей записи x02 из проверенных таблиц (NeuroKit2, v2_ecg, 0.60)."""
    records_path = APNEA_TABLES_DIR / "apnea_records.csv"
    summary_path = APNEA_TABLES_DIR / "apnea_summary.csv"
    if not records_path.exists():
        return None
    try:
        with records_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        return None
    record_row: dict[str, str] | None = None
    for row in rows:
        if (
            row.get("record") == "x02"
            and row.get("method") == "neurokit"
            and row.get("mode") == "v2_ecg"
            and abs(float(row.get("threshold", "nan")) - 0.6) < 1e-9
        ):
            record_row = dict(row)
            break
    if record_row is None:
        return None
    summary_row: dict[str, str] | None = None
    if summary_path.exists():
        try:
            with summary_path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if (
                        row.get("method") == "neurokit"
                        and row.get("mode") == "v2_ecg"
                        and abs(float(row.get("threshold", "nan")) - 0.6) < 1e-9
                    ):
                        summary_row = dict(row)
                        break
        except OSError, ValueError:
            summary_row = None
    return {
        "record": record_row,
        "summary": summary_row,
        "method": "NeuroKit2",
        "mode": "v2_ecg",
        "threshold": 0.6,
        "source": "машинные метки N (Apnea-ECG), не экспертные",
        "table": str(records_path.relative_to(CODE_ROOT)),
    }


@lru_cache(maxsize=1)
def _reproduce_module() -> Any | None:
    """Загружает scripts/reproduce_cases.py для переиспользования reconstruct_long_case."""
    path = CODE_ROOT / "scripts" / "reproduce_cases.py"
    if not path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("vkr_reproduce_cases", path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except ImportError, OSError, AttributeError, ValueError, SyntaxError:
        return None


@lru_cache(maxsize=8)
def _synthetic_full(
    synthetic_id: str, fs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if synthetic_id == "deleted_peak":
        x, truth = detection.artificial(fs, 30)
        proposals = np.delete(truth, 10)
    elif synthetic_id == "three_pulses":
        t = np.arange(2 * fs)
        y = np.zeros(len(t))
        for center in (0.4, 1.0, 1.6):
            y += np.exp(-0.5 * ((t - center * fs) / (0.022 * fs)) ** 2)
        x = y[:, None]
        truth = np.array(
            [int(round(0.4 * fs)), int(round(1.0 * fs)), int(round(1.6 * fs))],
            dtype=int,
        )
        proposals = np.array([int(round(0.4 * fs)), int(round(1.6 * fs))], dtype=int)
    elif synthetic_id == "regular":
        x, truth = make_regular_ecg(fs, 30, 75.0)
        proposals = truth.copy()
    else:
        raise ValueError(f"неизвестный синтетический пример: {synthetic_id}")
    return (
        np.asarray(x, dtype=float),
        np.asarray(truth, dtype=int),
        np.asarray(proposals, dtype=int),
    )


@lru_cache(maxsize=32)
def _load_signal_slice_cached(
    path_str: str,
    start: int,
    end: int,
    channels: tuple[str, ...],
    synthetic_id: str,
    fs: int,
) -> np.ndarray:
    if synthetic_id:
        x_full, _, _ = _synthetic_full(synthetic_id, fs)
        return np.asarray(x_full[start:end], dtype=float)
    path = Path(path_str)
    x = data_mod.read(path, start, end, list(channels))
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def load_signal_slice(spec: RecordSpec, start: int, end: int) -> np.ndarray:
    """Загружает срез сигнала [start, end) в исходных отсчётах."""
    start = max(0, min(int(start), spec.n_samples))
    end = max(start, min(int(end), spec.n_samples))
    if end <= start:
        return np.zeros((0, len(spec.channels)), dtype=float)
    path_str = str(spec.path) if spec.path is not None else ""
    arr = _load_signal_slice_cached(
        path_str,
        start,
        end,
        tuple(spec.channels),
        spec.synthetic_id,
        spec.fs,
    )
    return np.asarray(arr, dtype=float).copy()


@lru_cache(maxsize=32)
def _reference_peaks_cached(
    kind: str, synthetic_id: str, fs: int, path_str: str
) -> np.ndarray | None:
    if kind == "synthetic":
        _, truth, _ = _synthetic_full(synthetic_id, fs)
        return truth
    if kind == "apnea":
        path = Path(path_str)
        if not path.with_suffix(".qrs").exists():
            return None
        try:
            return np.asarray(data_mod.qrs(path), dtype=int)
        except OSError, ValueError:
            return None
    return None


def reference_peaks(spec: RecordSpec) -> np.ndarray | None:
    """Эталонные или машинные метки для записи (если есть)."""
    path_str = str(spec.path) if spec.path is not None else ""
    return _reference_peaks_cached(spec.kind, spec.synthetic_id, spec.fs, path_str)


_NOISE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, list[dict[str, Any]]]] = {}
_DETECTION_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_CACHE_STATS: dict[str, int] = {
    "noise_hit": 0,
    "noise_miss": 0,
    "detect_hit": 0,
    "detect_miss": 0,
}


def clear_caches() -> None:
    """Очищает кэши сигналов, помех, детекций и признаков."""
    _NOISE_CACHE.clear()
    _DETECTION_CACHE.clear()
    clear_feature_cache()
    for key in _CACHE_STATS:
        _CACHE_STATS[key] = 0


def cache_stats() -> dict[str, int]:
    """Счётчики попаданий и промахов кэша (для проверок)."""
    stats = dict(_CACHE_STATS)
    stats.update(feature_cache_stats())
    return stats


def apply_noise(
    x: np.ndarray,
    fs: int,
    key: str,
    kind: str,
    variant: str,
    channel: str,
    level: float,
    seed: int,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]], str | None]:
    """Применяет выбранный сценарий помехи v2 и кэширует реализацию.

    Возвращает ``(y, details, note)``. При ``none``/``control`` возвращает
    копию исходного сигнала. Для записи без PPG канал ``ppg`` не применяется,
    а ``both`` сводится к ``ecg`` с понятным примечанием.
    """
    if kind in ("none", "control"):
        return np.asarray(x, dtype=float).copy(), [], None
    if kind not in NOISE_KINDS:
        raise ValueError(f"неизвестный тип помехи: {kind}")
    if variant not in NOISE_VARIANTS.get(kind, ()):
        raise ValueError(f"неизвестный вариант помехи {kind}/{variant}")
    note: str | None = None
    if x.shape[1] == 1 and channel == "ppg":
        return (
            np.asarray(x, dtype=float).copy(),
            [],
            "PPG отсутствует — помеха на канал PPG не применена.",
        )
    if x.shape[1] == 1 and channel == "both":
        channel = "ecg"
        note = "PPG отсутствует — помеха применена только к каналу ЭКГ."
    if channel not in NOISE_CHANNELS:
        raise ValueError(f"неизвестный канал помехи: {channel}")
    noise_v2 = dict(config.get("noise_v2", {})) if isinstance(config, Mapping) else {}
    for kind_name in ("contact", "motion", "breathing", "weak"):
        noise_v2[f"{kind_name}_variants"] = [variant] if kind_name == kind else []
    levels = [float(v) for v in config.get("levels", NOISE_LEVELS)]
    if not levels:
        levels = list(NOISE_LEVELS)
    if kind == "weak" and variant == "snr":
        use_levels = levels
    else:
        use_levels = [float(level)]
    c = {"seed": int(seed), "levels": use_levels, "noise_v2": noise_v2}
    cache_key = (
        key,
        kind,
        variant,
        channel,
        float(level),
        int(seed),
        int(fs),
        _array_hash(x),
        _config_hash(noise_v2),
    )
    cached = _NOISE_CACHE.get(cache_key)
    if cached is not None:
        _CACHE_STATS["noise_hit"] += 1
        y_cached, details_cached = cached
        return y_cached.copy(), [dict(item) for item in details_cached], note
    _CACHE_STATS["noise_miss"] += 1
    for y, meta, details in noise.variants_v2(x, fs, key, c, peaks=None):
        if (
            meta.get("kind") == kind
            and meta.get("target") == channel
            and abs(float(meta.get("level", -1.0)) - float(level)) < 1e-9
            and meta.get("variant") == variant
        ):
            y_arr = np.asarray(y, dtype=float)
            details_list = [
                {**dict(item), "kind": kind, "variant": variant} for item in details
            ]
            if len(_NOISE_CACHE) > 64:
                _NOISE_CACHE.clear()
            _NOISE_CACHE[cache_key] = (y_arr, details_list)
            return y_arr.copy(), [dict(item) for item in details_list], note
    raise ValueError(f"сценарий помехи не найден: {kind}/{variant}/{channel}/{level}")


def _detect_cached(y: np.ndarray, fs: int, method: str) -> np.ndarray:
    key = (_array_hash(y), int(fs), method)
    cached = _DETECTION_CACHE.get(key)
    if cached is not None:
        _CACHE_STATS["detect_hit"] += 1
        return cached.copy()
    _CACHE_STATS["detect_miss"] += 1
    peaks = np.asarray(detection.detect(y[:, 0], fs, method), dtype=int)
    if len(_DETECTION_CACHE) > 64:
        _DETECTION_CACHE.clear()
    _DETECTION_CACHE[key] = peaks
    return peaks.copy()


@dataclass
class SignalState:
    """Состояние расчёта для режима «Разбор сигнала»."""

    spec: RecordSpec
    fs: int
    n_samples: int
    vis_start: int
    vis_end: int
    load_start: int
    load_end: int
    x: np.ndarray
    y: np.ndarray
    details: list[dict[str, Any]]
    peaks: np.ndarray
    other_peaks: np.ndarray | None
    reference_peaks: np.ndarray | None
    visible_peaks: np.ndarray
    visible_reference: np.ndarray | None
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
    source_label: str
    messages: list[str]
    noise_key: str
    mode: str
    threshold: float
    detector: str
    use_passed_peaks: bool
    legacy_threshold: float
    v2_threshold: float
    selected_rr: int | None = None
    control_case: str | None = None
    peak_source: str = "none"
    peak_source_label: str = "Пики не определены"
    requested_detector: str = ""


def _source_label(reference_source: str) -> str:
    if reference_source == "known_synthetic":
        return "известные синтетические пики"
    if reference_source == "machine_n":
        return "машинные метки N (Apnea-ECG), не экспертные"
    return "эталон отсутствует (только счётчики и сравнение с самим собой)"


def _signal_problem(x: np.ndarray, fs: int) -> str | None:
    if x.size == 0 or x.shape[0] == 0:
        return "Нет данных: пустой участок сигнала."
    if x.shape[0] < 2:
        return "Слишком короткий участок: меньше двух отсчётов."
    finite = np.isfinite(x[:, 0])
    if not finite.any():
        return "Сигнал пуст: все отсчёты NaN."
    if int(finite.sum()) < 2 * fs:
        return "Слишком короткий участок: меньше 2 секунд пригодного сигнала."
    if float(np.ptp(x[finite, 0])) == 0.0:
        return "Плоская линия: сигнал не меняется, детекция невозможна."
    return None


def _empty_state(
    spec: RecordSpec,
    *,
    vis_start: int,
    vis_end: int,
    load_start: int,
    load_end: int,
    x: np.ndarray,
    y: np.ndarray,
    details: list[dict[str, Any]],
    messages: list[str],
    noise_key: str,
    mode: str,
    threshold: float,
    detector: str,
    use_passed_peaks: bool,
    legacy_threshold: float,
    v2_threshold: float,
) -> SignalState:
    empty = np.array([], dtype=int)
    zero_counts = {"accept": 0, "review": 0, "reject": 0, "proposed": 0, "gaps": 0}
    return SignalState(
        spec=spec,
        fs=spec.fs,
        n_samples=spec.n_samples,
        vis_start=vis_start,
        vis_end=vis_end,
        load_start=load_start,
        load_end=load_end,
        x=x,
        y=y,
        details=details,
        peaks=empty,
        other_peaks=None,
        reference_peaks=None,
        visible_peaks=empty,
        visible_reference=None,
        records=[],
        visible_records=[],
        counts=dict(zero_counts),
        legacy_records=[],
        legacy_counts=dict(zero_counts),
        v2_records=[],
        v2_counts=dict(zero_counts),
        metrics=None,
        legacy_metrics=None,
        v2_metrics=None,
        source_label=_source_label(spec.reference_source),
        messages=messages,
        noise_key=noise_key,
        mode=mode,
        threshold=threshold,
        detector="none",
        use_passed_peaks=use_passed_peaks,
        legacy_threshold=legacy_threshold,
        v2_threshold=v2_threshold,
        peak_source="none",
        peak_source_label="Пики не определены",
        requested_detector=detector,
    )


def _control_case_incompatibility(
    spec: RecordSpec,
    control_case: str,
    *,
    detector: str,
    vis_start: int,
    vis_end: int,
    noise_kind: str,
) -> str | None:
    """Почему сохранённый контрольный случай нельзя показать на этом входе.

    Сохранённый поток пиков относится к конкретной записи, сегменту и методу.
    Если пользователь сменил детектор, сегмент, границы окна или включил
    помеху, подписывать старые координаты новым методом нельзя: возвращаем
    короткое объяснение перехода к свободному расчёту.
    """
    summary = control_case_summary(control_case)
    if summary is None:
        return (
            f"Сохранённый контрольный случай {control_case} не найден: "
            "показан свободный расчёт на выбранном участке."
        )
    found = find_record_by_segment(control_case)
    if found is None or found[1].id != spec.id:
        return (
            f"Контрольный случай {control_case} относится к другой записи или "
            "сегменту: показан свободный расчёт на выбранном участке."
        )
    if summary["fs"] != spec.fs:
        return (
            f"Частота контрольного случая {control_case} ({summary['fs']} Гц) "
            f"не совпадает с записью ({spec.fs} Гц): показан свободный расчёт "
            "на выбранном участке."
        )
    if detector != summary["method"]:
        return (
            f"Выбран детектор {detector}, а сохранённый поток контрольного "
            f"случая {control_case} получен методом {summary['method']}: "
            "сохранённые пики нельзя подписывать другим методом, поэтому "
            "показан свободный расчёт на выбранном участке."
        )
    if noise_kind not in ("none", "control"):
        return (
            f"Включена помеха ({noise_kind}), а сохранённый контрольный случай "
            f"{control_case} рассчитан на исходном сигнале: показан свободный "
            "расчёт на выбранном участке."
        )
    pair_start = summary["start"] - spec.segment_offset
    pair_end = summary["end"] - spec.segment_offset
    if not (vis_start <= pair_start and pair_end < vis_end):
        return (
            f"Контрольная пара {control_case} ({pair_start}–{pair_end} отсч.) "
            "не попадает в выбранное окно: показан свободный расчёт на "
            "выбранном участке."
        )
    return None


def _state_from_analysis(
    spec: RecordSpec,
    inp: AnalysisInput,
    analysis: AnalysisResult,
    *,
    mode: str,
    threshold: float,
) -> SignalState:
    """Собрать ``SignalState`` из подготовленного входа и единого расчёта."""
    return SignalState(
        spec=spec,
        fs=inp.fs,
        n_samples=inp.n_samples,
        vis_start=inp.vis_start,
        vis_end=inp.vis_end,
        load_start=inp.load_start,
        load_end=inp.load_end,
        x=inp.x,
        y=inp.y,
        details=inp.details,
        peaks=inp.peaks,
        other_peaks=inp.other_peaks,
        reference_peaks=inp.reference_peaks,
        visible_peaks=analysis.visible_peaks,
        visible_reference=analysis.visible_reference,
        records=analysis.records,
        visible_records=analysis.visible_records,
        counts=analysis.counts,
        legacy_records=analysis.legacy_records,
        legacy_counts=analysis.legacy_counts,
        v2_records=analysis.v2_records,
        v2_counts=analysis.v2_counts,
        metrics=analysis.metrics,
        legacy_metrics=analysis.legacy_metrics,
        v2_metrics=analysis.v2_metrics,
        source_label=inp.source_label,
        messages=inp.messages,
        noise_key=inp.noise_key,
        mode=mode,
        threshold=threshold,
        detector=inp.detector,
        use_passed_peaks=inp.use_passed_peaks,
        legacy_threshold=analysis.legacy_threshold,
        v2_threshold=analysis.v2_threshold,
        control_case=inp.control_case,
        peak_source=inp.peak_source,
        peak_source_label=inp.peak_source_label,
        requested_detector=inp.requested_detector,
    )


def _compute_control_case_state(
    spec: RecordSpec,
    *,
    control_case: str,
    start_s: float,
    end_s: float,
    detector: str,
    mode: str,
    threshold: float,
    cfg: Mapping[str, Any],
) -> SignalState | None:
    """Состояние контрольного случая на сохранённом потоке пиков.

    Блок и стык с предыдущим восстанавливаются через
    ``scripts/reproduce_cases.py:reconstruct_long_case``; повторная детекция
    на коротком участке не используется. Совместимость входа проверяется
    заранее в ``compute_signal_state``.
    """
    summary = control_case_summary(control_case)
    if summary is None or spec.path is None:
        return None
    repro = _reproduce_module()
    if repro is None:
        return None
    case = {
        "segment": control_case,
        "method": summary["method"],
        "start": summary["start"],
        "end": summary["end"],
        "offset": spec.segment_offset,
        "fs": spec.fs,
        "path": spec.path,
        "channels": list(spec.channels),
    }
    try:
        stream = repro.load_stream(control_case)
        result = repro.reconstruct_long_case(case, stream)
    except OSError, ValueError, KeyError, TypeError, IndexError:
        return None
    x = np.asarray(result["x"], dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] == 0:
        return None
    fs = spec.fs
    load_start = int(result["a"])
    load_end = load_start + len(x)
    vis_start = max(load_start, min(int(round(start_s * fs)), load_end))
    vis_end = max(vis_start, min(int(round(end_s * fs)), load_end))
    if vis_end <= vis_start:
        return None
    peaks = np.asarray(result["peaks"], dtype=int)
    other_method = "neurokit" if summary["method"] == "xqrs" else "xqrs"
    try:
        other_rows = repro.method_rows(stream, other_method)
        other_samples = (
            np.array([int(row["sample"]) for row in other_rows], dtype=int)
            - spec.segment_offset
        )
        other_loaded = other_samples[
            (other_samples >= load_start) & (other_samples < load_end)
        ]
        other_peaks: np.ndarray | None = (
            np.asarray(other_loaded - load_start, dtype=int)
            if len(other_loaded)
            else None
        )
    except KeyError, TypeError, ValueError:
        other_peaks = None
    ref_full = reference_peaks(spec)
    if ref_full is not None:
        ref_loaded = ref_full[(ref_full >= load_start) & (ref_full < load_end)]
        reference_loaded: np.ndarray | None = np.asarray(
            ref_loaded - load_start, dtype=int
        )
    else:
        reference_loaded = None
    messages: list[str] = []
    messages.append(
        f"Контрольный случай {control_case}: сохранённый поток пиков "
        f"({summary['method']}), проблемный RR {summary['duration_s']:.3f} с, "
        f"сохранённое решение {summary['decision']} (v2_ecg)."
    )
    if len(peaks) < 2:
        messages.append("Недостаточно пиков для RR-интервалов: найдено меньше двух.")
    y = x.copy()
    inp = AnalysisInput(
        x=x,
        y=y,
        fs=fs,
        load_start=load_start,
        load_end=load_end,
        vis_start=vis_start,
        vis_end=vis_end,
        peaks=peaks,
        other_peaks=other_peaks,
        reference_peaks=reference_loaded,
        reference_full=ref_full,
        source_label=_source_label(spec.reference_source),
        messages=messages,
        noise_key=f"{spec.id}:{load_start}:{load_end}",
        control_case=control_case,
        use_passed_peaks=False,
        peak_source="saved_stream",
        peak_source_label=f"Сохранённый поток пиков ({summary['method']})",
        detector=summary["method"],
        requested_detector=detector,
        details=[],
        n_samples=int(result["n"]),
    )
    analysis = analyze(inp, mode=mode, threshold=float(threshold), config=cfg)
    return _state_from_analysis(
        spec, inp, analysis, mode=mode, threshold=float(threshold)
    )


def compute_signal_state(
    spec: RecordSpec,
    *,
    start_s: float,
    end_s: float,
    detector: str,
    mode: str,
    threshold: float,
    noise_kind: str = "none",
    noise_variant: str = "control",
    noise_channel: str = "ecg",
    noise_level: float = 0.25,
    seed: int = 20261219,
    config: Mapping[str, Any] | None = None,
    use_passed_peaks: bool = False,
    context_s_override: float | None = None,
    control_case: str | None = None,
) -> SignalState:
    """Полный расчёт для видимого участка с контекстом.

    Сигнал загружается с контекстом ``context_s`` из конфигурации, помеха и
    детекция кэшируются по сценарию/seed, а при смене порога пересчитываются
    только решения. Метрики считаются на видимом срезе; ``wrong`` оценивается
    только если весь эталон записи лежит внутри этого среза.
    """
    cfg = dict(config) if config is not None else working_config()
    fs = spec.fs
    n = spec.n_samples
    duration = spec.duration_s
    if fs <= 0 or n <= 0:
        raise ValueError(
            "Некорректные параметры записи: fs и число отсчётов должны быть > 0."
        )
    start_s = max(0.0, min(float(start_s), duration))
    end_s = max(0.0, min(float(end_s), duration))
    if end_s <= start_s:
        raise ValueError(
            "Некорректный участок времени: конец должен быть больше начала."
        )
    vis_start = max(0, min(int(round(start_s * fs)), n))
    vis_end = max(0, min(int(round(end_s * fs)), n))
    if vis_end <= vis_start:
        raise ValueError(
            "Некорректный участок времени: после перевода в отсчёты он пуст."
        )
    ctx_s = (
        float(context_s_override) if context_s_override is not None else context_s(cfg)
    )
    ctx = max(0, int(round(ctx_s * fs)))
    load_start = max(0, vis_start - ctx)
    load_end = min(n, vis_end + ctx)
    canonical = rejection.resolve_rejection_mode(mode)
    legacy_threshold = default_threshold(cfg, "legacy")
    v2_threshold = (
        float(threshold) if canonical == "v2_ecg" else default_threshold(cfg, "v2_ecg")
    )
    messages: list[str] = []
    if control_case is not None:
        reason = _control_case_incompatibility(
            spec,
            control_case,
            detector=detector,
            vis_start=vis_start,
            vis_end=vis_end,
            noise_kind=noise_kind,
        )
        if reason is None:
            control_state = _compute_control_case_state(
                spec,
                control_case=control_case,
                start_s=start_s,
                end_s=end_s,
                detector=detector,
                mode=canonical,
                threshold=float(threshold),
                cfg=cfg,
            )
            if control_state is not None:
                return control_state
            messages.append(
                f"Не удалось восстановить сохранённый контрольный случай "
                f"{control_case} (файл потока или записи недоступен): показан "
                "свободный расчёт на выбранном участке."
            )
        else:
            messages.append(reason)
    noise_key = f"{spec.id}:{load_start}:{load_end}"
    try:
        x = load_signal_slice(spec, load_start, load_end)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать сигнал: {exc}") from exc
    if x.shape[0] == 0:
        return _empty_state(
            spec,
            vis_start=vis_start,
            vis_end=vis_end,
            load_start=load_start,
            load_end=load_end,
            x=x,
            y=x,
            details=[],
            messages=[*messages, "Нет данных: пустой участок сигнала."],
            noise_key=noise_key,
            mode=canonical,
            threshold=float(threshold),
            detector=detector,
            use_passed_peaks=use_passed_peaks,
            legacy_threshold=legacy_threshold,
            v2_threshold=v2_threshold,
        )
    if not spec.has_ecg:
        channels_text = ", ".join(spec.channels) if spec.channels else "—"
        messages.append(
            "ЭКГ-отведение не найдено: в записи нет допустимого отведения ЭКГ "
            f"(доступные каналы: {channels_text}). Детекция R-пиков отключена; "
            "PLETH показана отдельно как PPG."
        )
        return _empty_state(
            spec,
            vis_start=vis_start,
            vis_end=vis_end,
            load_start=load_start,
            load_end=load_end,
            x=x,
            y=x,
            details=[],
            messages=messages,
            noise_key=noise_key,
            mode=canonical,
            threshold=float(threshold),
            detector=detector,
            use_passed_peaks=use_passed_peaks,
            legacy_threshold=legacy_threshold,
            v2_threshold=v2_threshold,
        )
    try:
        y, details, noise_note = apply_noise(
            x,
            fs,
            noise_key,
            noise_kind,
            noise_variant,
            noise_channel,
            noise_level,
            seed,
            cfg,
        )
    except ValueError as exc:
        raise ValueError(f"Не удалось применить помеху: {exc}") from exc
    if noise_note:
        messages.append(noise_note)
    problem = _signal_problem(y, fs)
    if problem is not None:
        messages.append(problem)
        return _empty_state(
            spec,
            vis_start=vis_start,
            vis_end=vis_end,
            load_start=load_start,
            load_end=load_end,
            x=x,
            y=y,
            details=details,
            messages=messages,
            noise_key=noise_key,
            mode=canonical,
            threshold=float(threshold),
            detector=detector,
            use_passed_peaks=use_passed_peaks,
            legacy_threshold=legacy_threshold,
            v2_threshold=v2_threshold,
        )
    if (
        spec.kind == "synthetic"
        and spec.synthetic_id in ("deleted_peak", "three_pulses")
        and use_passed_peaks
    ):
        _, _, proposals = _synthetic_full(spec.synthetic_id, fs)
        peaks_abs = proposals[(proposals >= load_start) & (proposals < load_end)]
        peaks = np.asarray(peaks_abs - load_start, dtype=int)
        other_peaks: np.ndarray | None = None
        peak_source = "passed"
        peak_source_label = "Переданные пики (заданы в примере)"
        actual_detector = "passed"
    else:
        try:
            peaks = _detect_cached(y, fs, detector)
        except (ImportError, ValueError, RuntimeError) as exc:
            messages.append(f"Детектор {detector} не смог обработать сигнал: {exc}")
            peaks = np.array([], dtype=int)
        other_method = "xqrs" if detector != "xqrs" else "neurokit"
        try:
            other = _detect_cached(y, fs, other_method)
            other_peaks = other if len(other) else None
        except ImportError, ValueError, RuntimeError:
            other_peaks = None
        peak_source = "detected"
        peak_source_label = f"Найденные пики ({detector})"
        actual_detector = detector
    ref_full = reference_peaks(spec)
    if ref_full is not None:
        ref_loaded = ref_full[(ref_full >= load_start) & (ref_full < load_end)]
        reference_loaded: np.ndarray | None = np.asarray(
            ref_loaded - load_start, dtype=int
        )
    else:
        reference_loaded = None
    if len(peaks) < 2:
        messages.append("Недостаточно пиков для RR-интервалов: найдено меньше двух.")
    inp = AnalysisInput(
        x=x,
        y=y,
        fs=fs,
        load_start=load_start,
        load_end=load_end,
        vis_start=vis_start,
        vis_end=vis_end,
        peaks=peaks,
        other_peaks=other_peaks,
        reference_peaks=reference_loaded,
        reference_full=ref_full,
        source_label=_source_label(spec.reference_source),
        messages=messages,
        noise_key=noise_key,
        control_case=None,
        use_passed_peaks=use_passed_peaks,
        peak_source=peak_source,
        peak_source_label=peak_source_label,
        detector=actual_detector,
        requested_detector=detector,
        details=details,
        n_samples=n,
    )
    analysis = analyze(inp, mode=canonical, threshold=float(threshold), config=cfg)
    return _state_from_analysis(
        spec, inp, analysis, mode=canonical, threshold=float(threshold)
    )


def resolve_run_dir(run_dir: Path | str | None = None) -> Path:
    """Рабочий каталог разметки: переданный или текущий MANUAL_REVIEW_DIR."""
    if run_dir is not None:
        return Path(run_dir)
    return Path(MANUAL_REVIEW_DIR)


def blind_dir(run_dir: Path | str | None = None) -> Path:
    """Каталог blind/ выбранного run-каталога."""
    if run_dir is not None:
        return Path(run_dir) / "blind"
    if Path(BLIND_DIR) != Path(MANUAL_REVIEW_DIR) / "blind":
        return Path(BLIND_DIR)
    return Path(MANUAL_REVIEW_DIR) / "blind"


def private_dir(run_dir: Path | str | None = None) -> Path:
    """Каталог private/ выбранного run-каталога."""
    if run_dir is not None:
        return Path(run_dir) / "private"
    if Path(PRIVATE_DIR) != Path(MANUAL_REVIEW_DIR) / "private":
        return Path(PRIVATE_DIR)
    return Path(MANUAL_REVIEW_DIR) / "private"


def reviewers_dir(run_dir: Path | str | None = None) -> Path:
    """Каталог reviewers/ выбранного run-каталога."""
    if run_dir is not None:
        return Path(run_dir) / "reviewers"
    if Path(REVIEWERS_DIR) != Path(MANUAL_REVIEW_DIR) / "reviewers":
        return Path(REVIEWERS_DIR)
    return Path(MANUAL_REVIEW_DIR) / "reviewers"


def load_blind_windows(
    run_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Читает только blind/windows.csv (без служебных полей)."""
    path = blind_dir(run_dir) / "windows.csv"
    if not path.exists():
        raise ValueError(
            f"Слепой набор не найден: нет файла {path}. "
            "Выполните prepare-blind для создания копии."
        )
    windows = load_windows(path)
    allowed = ("window_id", "fs", "duration_s", "n_samples")
    return {
        str(window_id): {key: item[key] for key in allowed if key in item}
        for window_id, item in windows.items()
    }


def load_blind_signals(
    run_dir: Path | str | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Читает только blind/signals.npz (только ЭКГ)."""
    path = blind_dir(run_dir) / "signals.npz"
    if not path.exists():
        raise ValueError(
            f"Слепой набор не найден: нет файла {path}. "
            "Выполните prepare-blind для создания копии."
        )
    signals = load_signals(path)
    return {
        str(window_id): {"ecg": data["ecg"]}
        for window_id, data in signals.items()
        if "ecg" in data
    }


def load_blind_instruction(run_dir: Path | str | None = None) -> str:
    """Короткая инструкция рецензенту из docs или run-каталога."""
    for path in (
        CODE_ROOT / "docs" / "reviewer-instruction.md",
        resolve_run_dir(run_dir) / "instruction.md",
    ):
        if path.exists():
            try:
                return path.read_text()
            except OSError:
                continue
    return "Инструкция рецензенту не найдена."
