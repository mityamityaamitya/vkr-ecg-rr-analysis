"""Обезличенный локальный набор окон для ручной проверки и оценка по меткам.

Набор строится из сохранённых окон шумового эксперимента: стратифицированно
по split/category/third, с фиксированным seed. Обезличенный файл не содержит
patient/record/segment/координат; соответствие window_id -> исходные координаты
хранится только в локальном key.csv. Предложения методов в шаблон не попадают.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import data as data_mod
from .evaluation import match
from .sampling import load_catalog

ACTIONS = ("accept", "correct", "reject", "unreadable")
LABEL_COLUMNS = [
    "window_id",
    "reviewer",
    "peaks",
    "unreadable_start",
    "unreadable_end",
    "corrected",
    "action",
    "notes",
]
KEY_COLUMNS = [
    "window_id",
    "patient",
    "record",
    "split",
    "third",
    "category",
    "reason",
    "segment",
    "segment_offset",
    "start",
    "stop",
    "local_start",
    "local_stop",
    "fs",
    "duration_s",
]
QUALITY_FIELDS = (
    "category",
    "reason",
    "missing",
    "flat",
    "rail",
    "span",
    "drift",
    "high",
    "similarity",
    "ambiguous",
)
ANON_COLUMNS = [
    "window_id",
    "split",
    "fs",
    "duration_s",
    "channels",
    "category",
    "reason",
    *[f"ecg_{key}" for key in QUALITY_FIELDS],
    *[f"ppg_{key}" for key in QUALITY_FIELDS],
]
STRATA = ("split", "category", "third")


@dataclass(frozen=True)
class Label:
    """Проверенная вручную разметка одного окна."""

    window_id: str
    reviewer: str
    peaks: tuple[int, ...]
    unreadable: tuple[tuple[int, int], ...]
    corrected: bool
    action: str
    notes: str = ""


def _seed_int(seed: int, *parts: Any) -> int:
    text = "/".join(str(v) for v in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def select_windows(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261219,
    per_stratum: int = 4,
    strata: Sequence[str] = STRATA,
) -> list[dict[str, Any]]:
    """Детерминированный стратифицированный отбор без возвращения.

    Внутри страты окна выбираются по кругу из разных записей, чтобы не
    собрать все окна из одной записи. Итоговый порядок перемешивается seed.
    """
    if per_stratum < 1:
        raise ValueError("per_stratum должно быть >= 1")
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(str(row[name]) for name in strata)
        groups.setdefault(key, []).append(dict(row))
    selected: list[dict[str, Any]] = []
    for key in sorted(groups):
        rng = np.random.default_rng(_seed_int(seed, "select", *key))
        by_record: dict[str, list[dict[str, Any]]] = {}
        for row in groups[key]:
            by_record.setdefault(str(row["record"]), []).append(row)
        records = sorted(by_record)
        order = rng.permutation(len(records))
        queues: list[list[dict[str, Any]]] = []
        for idx in order:
            items = by_record[records[int(idx)]]
            perm = rng.permutation(len(items))
            queues.append([items[int(j)] for j in perm])
        picked: list[dict[str, Any]] = []
        while len(picked) < per_stratum and any(queues):
            for queue in queues:
                if queue and len(picked) < per_stratum:
                    picked.append(queue.pop(0))
        selected.extend(picked)
    rng = np.random.default_rng(_seed_int(seed, "order"))
    perm = rng.permutation(len(selected))
    return [selected[int(i)] for i in perm]


def anonymize(
    selected: Sequence[Mapping[str, Any]],
    *,
    prefix: str = "W",
    width: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Присваивает window_id и разделяет обезличенные данные и локальный ключ."""
    anon: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        window_id = f"{prefix}{index:0{width}d}"
        segment_offset = int(row["segment_offset"])
        start = int(row["start"])
        stop = int(row["stop"])
        anon_row: dict[str, Any] = {
            "window_id": window_id,
            "split": row["split"],
            "fs": int(row["fs"]),
            "duration_s": float(row["duration_s"]),
            "channels": "ecg+ppg",
            "category": row["category"],
            "reason": row.get("reason", ""),
        }
        for prefix_name in ("ecg", "ppg"):
            for field in QUALITY_FIELDS:
                anon_row[f"{prefix_name}_{field}"] = row.get(
                    f"{prefix_name}_{field}", ""
                )
        anon.append(anon_row)
        key.append(
            {
                "window_id": window_id,
                "patient": row["patient"],
                "record": row["record"],
                "split": row["split"],
                "third": int(row["third"]),
                "category": row["category"],
                "reason": row.get("reason", ""),
                "segment": row["segment"],
                "segment_offset": segment_offset,
                "start": start,
                "stop": stop,
                "local_start": start - segment_offset,
                "local_stop": stop - segment_offset,
                "fs": int(row["fs"]),
                "duration_s": float(row["duration_s"]),
            }
        )
    return anon, key


def _empty_label_row(window_id: str) -> dict[str, str]:
    return {name: "" for name in LABEL_COLUMNS} | {"window_id": window_id}


def _default_signal_reader(
    key_row: Mapping[str, Any], segments: Mapping[str, Mapping[str, Any]]
) -> tuple[np.ndarray, np.ndarray]:
    segment = segments[str(key_row["segment"])]
    x = data_mod.read(
        Path(str(segment["path"])),
        int(key_row["local_start"]),
        int(key_row["local_stop"]),
        ["II", "PLETH"],
    )
    return np.asarray(x[:, 0], dtype=float), np.asarray(x[:, 1], dtype=float)


def build_review_set(
    windows_csv: Path | str,
    out_dir: Path | str,
    *,
    seed: int = 20261219,
    per_stratum: int = 4,
    tables_dir: Path | str = "results/tables",
    docs_summary: Path | str | None = None,
    read_signal: bool = True,
    signal_reader: Callable[
        [Mapping[str, Any], Mapping[str, Mapping[str, Any]]],
        tuple[np.ndarray, np.ndarray],
    ]
    | None = None,
) -> dict[str, Any]:
    """Создаёт обезличенный набор, локальный ключ, шаблоны и сигналы."""
    windows_csv = Path(windows_csv)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(windows_csv)
    selected = select_windows(rows, seed=seed, per_stratum=per_stratum)
    anon, key = anonymize(selected)
    _write_csv(out_dir / "windows.csv", anon, ANON_COLUMNS)
    _write_csv(out_dir / "key.csv", key, KEY_COLUMNS)
    template = [_empty_label_row(row["window_id"]) for row in anon]
    _write_csv(out_dir / "labels_template.csv", template, LABEL_COLUMNS)
    _write_csv(out_dir / "labels_reviewer2_template.csv", template, LABEL_COLUMNS)

    signals_path = out_dir / "signals.npz"
    if read_signal:
        reader = signal_reader or _default_signal_reader
        _, segments = load_catalog(Path(tables_dir))
        seg_map = {str(seg["segment"]): seg for seg in segments}
        arrays: dict[str, np.ndarray] = {}
        for key_row in key:
            ecg, ppg = reader(key_row, seg_map)
            arrays[f"{key_row['window_id']}_ecg"] = np.asarray(ecg, dtype=float)
            arrays[f"{key_row['window_id']}_ppg"] = np.asarray(ppg, dtype=float)
        np.savez_compressed(signals_path, **arrays)  # type: ignore[arg-type]

    by_split_category = Counter((r["split"], r["category"]) for r in anon)
    by_split_category_third = Counter(
        (r["split"], r["category"], r["third"]) for r in key
    )
    by_record = Counter(r["record"] for r in key)
    summary: dict[str, Any] = {
        "seed": seed,
        "per_stratum": per_stratum,
        "strata": list(STRATA),
        "selection_rule": (
            "стратифицированно по split/category/third; внутри страты окна "
            "выбираются по кругу из разных записей после перемешивания seed; "
            "итоговый порядок перемешан seed; window_id присвоены по порядку"
        ),
        "n_windows": len(anon),
        "stratification": {
            "by_split_category": {
                f"{split}/{category}": count
                for (split, category), count in sorted(by_split_category.items())
            },
            "by_split_category_third": {
                f"{split}/{category}/{third}": count
                for (split, category, third), count in sorted(
                    by_split_category_third.items()
                )
            },
            "by_record": dict(sorted(by_record.items())),
        },
        "labels_available": False,
        "status": "ожидает ручной разметки",
        "paths": {
            "windows": str(out_dir / "windows.csv"),
            "key": str(out_dir / "key.csv"),
            "signals": str(signals_path) if read_signal else None,
            "labels_template": str(out_dir / "labels_template.csv"),
            "labels_reviewer2_template": str(out_dir / "labels_reviewer2_template.csv"),
            "summary": str(out_dir / "summary.json"),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    if docs_summary is not None:
        compact = {
            "seed": seed,
            "per_stratum": per_stratum,
            "strata": list(STRATA),
            "selection_rule": summary["selection_rule"],
            "n_windows": len(anon),
            "stratification": {
                "by_split_category": summary["stratification"]["by_split_category"],
                "by_split_category_third": summary["stratification"][
                    "by_split_category_third"
                ],
            },
            "labels_available": False,
            "status": "ожидает ручной разметки",
            "paths": {
                "windows": "results/v2/20261219-v2/evaluation/review_set/windows.csv",
                "key": "results/v2/20261219-v2/evaluation/review_set/key.csv",
                "signals": "results/v2/20261219-v2/evaluation/review_set/signals.npz",
                "labels_template": (
                    "results/v2/20261219-v2/evaluation/review_set/labels_template.csv"
                ),
                "labels_reviewer2_template": (
                    "results/v2/20261219-v2/evaluation/review_set/"
                    "labels_reviewer2_template.csv"
                ),
                "summary": (
                    "results/v2/20261219-v2/evaluation/review_set/summary.json"
                ),
            },
            "note": (
                "key.csv и signals.npz хранятся только локально; в docs нет "
                "идентификаторов пациентов и волн"
            ),
        }
        docs_path = Path(docs_summary)
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2))
    return summary


def parse_peaks(text: str | None) -> tuple[int, ...]:
    """Разбирает отсчёты пиков: целые, строго возрастающие, без дубликатов."""
    if text is None:
        return ()
    parts = str(text).split()
    if not parts:
        return ()
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"пики должны быть целыми отсчётами: {text!r}") from exc
    if any(value < 0 for value in values):
        raise ValueError("отсчёты пиков не могут быть отрицательными")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("пики должны быть строго возрастающими без дубликатов")
    return tuple(values)


def format_peaks(peaks: Sequence[int]) -> str:
    return " ".join(str(int(p)) for p in peaks)


def parse_unreadable(
    start_text: str | None, end_text: str | None
) -> tuple[tuple[int, int], ...]:
    """Разбирает пары границ нечитаемых участков через ';'."""
    starts = [part.strip() for part in str(start_text or "").split(";")]
    ends = [part.strip() for part in str(end_text or "").split(";")]
    starts = [part for part in starts if part]
    ends = [part for part in ends if part]
    if len(starts) != len(ends):
        raise ValueError("число начал и концов нечитаемых участков не совпадает")
    pairs: list[tuple[int, int]] = []
    for start_raw, end_raw in zip(starts, ends):
        try:
            start, end = int(start_raw), int(end_raw)
        except ValueError as exc:
            raise ValueError("границы нечитаемых участков должны быть целыми") from exc
        if start < 0 or end <= start:
            raise ValueError(f"некорректный нечитаемый участок [{start}, {end})")
        pairs.append((start, end))
    pairs.sort()
    for (_, prev_end), (next_start, _) in zip(pairs, pairs[1:]):
        if next_start < prev_end:
            raise ValueError("нечитаемые участки пересекаются")
    return tuple(pairs)


def format_unreadable(pairs: Sequence[tuple[int, int]]) -> tuple[str, str]:
    return (
        ";".join(str(int(start)) for start, _ in pairs),
        ";".join(str(int(end)) for _, end in pairs),
    )


def _parse_bool(value: Any) -> bool:
    text = str(value or "").strip().lower()
    if text in ("", "0", "false", "no", "нет"):
        return False
    if text in ("1", "true", "yes", "да"):
        return True
    raise ValueError(f"не удалось разобрать логическое значение: {value!r}")


def _window_samples(window: Mapping[str, Any]) -> int:
    if "n_samples" in window:
        return int(window["n_samples"])
    return int(round(float(window["duration_s"]) * int(window["fs"])))


def _in_unreadable(sample: int, unreadable: Sequence[tuple[int, int]]) -> bool:
    return any(start <= sample < end for start, end in unreadable)


def _overlaps_unreadable(
    start: int, end: int, unreadable: Sequence[tuple[int, int]]
) -> bool:
    return any(u_start < end and u_end > start for u_start, u_end in unreadable)


def load_labels(
    path: Path | str,
    windows: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    allow_empty: bool = False,
) -> dict[str, Label]:
    """Загружает и проверяет CSV разметки. Пустые строки шаблона пропускаются
    только при allow_empty=True."""
    path = Path(path)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("пустой файл разметки")
        missing = [name for name in LABEL_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"в разметке нет колонок: {', '.join(missing)}")
        rows = list(reader)
    labels: dict[str, Label] = {}
    for line_no, row in enumerate(rows, start=2):
        window_id = str(row.get("window_id", "")).strip()
        if not window_id:
            raise ValueError(f"строка {line_no}: пустой window_id")
        if window_id in labels:
            raise ValueError(f"строка {line_no}: повтор window_id {window_id}")
        filled = any(
            str(row.get(name, "")).strip()
            for name in (
                "reviewer",
                "peaks",
                "unreadable_start",
                "unreadable_end",
                "action",
                "notes",
            )
        )
        if not filled:
            if allow_empty:
                continue
            raise ValueError(
                f"строка {line_no}: разметка окна {window_id} не заполнена"
            )
        if windows is not None and window_id not in windows:
            raise ValueError(f"строка {line_no}: неизвестный window_id {window_id}")
        reviewer = str(row.get("reviewer", "")).strip()
        if not reviewer:
            raise ValueError(f"строка {line_no}: не указан reviewer")
        action = str(row.get("action", "")).strip().lower()
        if action not in ACTIONS:
            raise ValueError(
                f"строка {line_no}: action должен быть одним из {', '.join(ACTIONS)}"
            )
        try:
            peaks = parse_peaks(row.get("peaks"))
            unreadable = parse_unreadable(
                row.get("unreadable_start"), row.get("unreadable_end")
            )
            corrected = _parse_bool(row.get("corrected"))
        except ValueError as exc:
            raise ValueError(f"строка {line_no} ({window_id}): {exc}") from exc
        if action == "unreadable" and not unreadable:
            raise ValueError(
                f"строка {line_no} ({window_id}): action=unreadable без границ участка"
            )
        if windows is not None:
            n_samples = _window_samples(windows[window_id])
            for peak in peaks:
                if peak >= n_samples:
                    raise ValueError(
                        f"строка {line_no} ({window_id}): пик {peak} вне окна "
                        f"[0, {n_samples})"
                    )
            for start, end in unreadable:
                if end > n_samples:
                    raise ValueError(
                        f"строка {line_no} ({window_id}): нечитаемый участок "
                        f"[{start}, {end}) вне окна [0, {n_samples})"
                    )
        for peak in peaks:
            if _in_unreadable(peak, unreadable):
                raise ValueError(
                    f"строка {line_no} ({window_id}): пик {peak} попадает в "
                    "нечитаемый участок"
                )
        labels[window_id] = Label(
            window_id=window_id,
            reviewer=reviewer,
            peaks=peaks,
            unreadable=unreadable,
            corrected=corrected,
            action=action,
            notes=str(row.get("notes", "")).strip(),
        )
    return labels


def label_to_row(label: Label) -> dict[str, Any]:
    start, end = format_unreadable(label.unreadable)
    return {
        "window_id": label.window_id,
        "reviewer": label.reviewer,
        "peaks": format_peaks(label.peaks),
        "unreadable_start": start,
        "unreadable_end": end,
        "corrected": "true" if label.corrected else "false",
        "action": label.action,
        "notes": label.notes,
    }


def write_labels(path: Path | str, labels: Mapping[str, Label]) -> None:
    rows = [label_to_row(labels[wid]) for wid in sorted(labels)]
    _write_csv(Path(path), rows, LABEL_COLUMNS)


def _as_label(value: Label | Mapping[str, Any]) -> Label:
    if isinstance(value, Label):
        return value
    return Label(
        window_id=str(value["window_id"]),
        reviewer=str(value.get("reviewer", "")),
        peaks=tuple(int(p) for p in value.get("peaks", ())),
        unreadable=tuple(
            (int(start), int(end)) for start, end in value.get("unreadable", ())
        ),
        corrected=bool(value.get("corrected", False)),
        action=str(value.get("action", "")),
        notes=str(value.get("notes", "")),
    )


def resolve_discrepancies(
    labels1: Mapping[str, Label | Mapping[str, Any]],
    labels2: Mapping[str, Label | Mapping[str, Any]],
    *,
    peak_tolerance_samples: int = 2,
) -> dict[str, Any]:
    """Согласует двух рецензентов; расхождения попадают в disputed."""
    if peak_tolerance_samples < 0:
        raise ValueError("peak_tolerance_samples должно быть >= 0")
    first = {wid: _as_label(value) for wid, value in labels1.items()}
    second = {wid: _as_label(value) for wid, value in labels2.items()}
    resolved: dict[str, Label] = {}
    disputed: list[dict[str, Any]] = []
    for window_id in sorted(set(first) | set(second)):
        a = first.get(window_id)
        b = second.get(window_id)
        reasons: list[str] = []
        if a is None or b is None:
            reasons.append("missing")
        else:
            if a.action != b.action:
                reasons.append("action")
            if a.unreadable != b.unreadable:
                reasons.append("unreadable")
            if len(a.peaks) != len(b.peaks) or any(
                abs(x - y) > peak_tolerance_samples for x, y in zip(a.peaks, b.peaks)
            ):
                reasons.append("peaks")
            if a.corrected != b.corrected:
                reasons.append("corrected")
        if reasons:
            disputed.append(
                {
                    "window_id": window_id,
                    "reasons": reasons,
                    "labels1": label_to_row(a) if a is not None else None,
                    "labels2": label_to_row(b) if b is not None else None,
                }
            )
        else:
            assert a is not None
            resolved[window_id] = a
    return {
        "resolved": resolved,
        "disputed": disputed,
        "counts": {
            "total": len(set(first) | set(second)),
            "agreed": len(resolved),
            "disputed": len(disputed),
        },
    }


def load_windows(path: Path | str) -> dict[str, dict[str, Any]]:
    rows = _read_csv(Path(path))
    windows: dict[str, dict[str, Any]] = {}
    for row in rows:
        window_id = str(row["window_id"])
        fs = int(row["fs"])
        duration_s = float(row["duration_s"])
        windows[window_id] = dict(row) | {
            "fs": fs,
            "duration_s": duration_s,
            "n_samples": int(round(fs * duration_s)),
        }
    return windows


def load_key(path: Path | str) -> dict[str, dict[str, Any]]:
    return {str(row["window_id"]): dict(row) for row in _read_csv(Path(path))}


def load_signals(path: Path | str) -> dict[str, dict[str, np.ndarray]]:
    signals: dict[str, dict[str, np.ndarray]] = {}
    with np.load(Path(path)) as archive:
        for name in archive.files:
            if name.endswith("_ecg"):
                window_id = name[: -len("_ecg")]
                signals.setdefault(window_id, {})["ecg"] = np.asarray(
                    archive[name], dtype=float
                )
            elif name.endswith("_ppg"):
                window_id = name[: -len("_ppg")]
                signals.setdefault(window_id, {})["ppg"] = np.asarray(
                    archive[name], dtype=float
                )
    return signals


def load_proposals(path: Path | str) -> dict[str, dict[str, dict[str, Any]]]:
    """CSV предложений: window_id, method, peaks, опционально accepted."""
    proposals: dict[str, dict[str, dict[str, Any]]] = {}
    for line_no, row in enumerate(_read_csv(Path(path)), start=2):
        window_id = str(row.get("window_id", "")).strip()
        method = str(row.get("method", "")).strip()
        if not window_id or not method:
            raise ValueError(f"строка {line_no}: нужны window_id и method")
        if method in proposals.get(window_id, {}):
            raise ValueError(
                f"строка {line_no}: повтор предложений {window_id}/{method}"
            )
        try:
            peaks = parse_peaks(row.get("peaks"))
            accepted_raw = row.get("accepted")
            accepted = (
                parse_peaks(accepted_raw)
                if accepted_raw is not None and str(accepted_raw).strip()
                else peaks
            )
        except ValueError as exc:
            raise ValueError(f"строка {line_no}: {exc}") from exc
        proposals.setdefault(window_id, {})[method] = {
            "peaks": peaks,
            "accepted": accepted,
        }
    return proposals


def _metric(numerator: int | float | None, denominator: int | float | None) -> dict:
    if numerator is None or denominator is None or denominator == 0:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": None,
            "status": "нет оценки",
        }
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator,
        "status": "ok",
    }


def _readable_pairs(
    peaks: np.ndarray, unreadable: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for a, b in zip(peaks, peaks[1:]):
        if _in_unreadable(int(a), unreadable) or _in_unreadable(int(b), unreadable):
            continue
        if _overlaps_unreadable(int(a), int(b), unreadable):
            continue
        pairs.append((int(a), int(b)))
    return pairs


def _window_metrics(
    ref: np.ndarray,
    pred: np.ndarray,
    accepted: np.ndarray,
    unreadable: Sequence[tuple[int, int]],
    fs: int,
    tolerance_ms: float,
    complete: bool,
) -> dict[str, Any]:
    ref_readable = np.array(
        [int(p) for p in ref if not _in_unreadable(int(p), unreadable)], dtype=int
    )
    pred_readable = np.array(
        [int(p) for p in pred if not _in_unreadable(int(p), unreadable)], dtype=int
    )
    accepted_readable = np.array(
        [int(p) for p in accepted if not _in_unreadable(int(p), unreadable)], dtype=int
    )
    tol = tolerance_ms * fs / 1000
    idx = match(ref_readable, pred_readable, tol)
    tp = int((idx >= 0).sum())
    fp = len(pred_readable) - tp
    fn = len(ref_readable) - tp
    ref_pairs = _readable_pairs(ref, unreadable)
    ref_pair_set = set(ref_pairs)
    pred_pairs = _readable_pairs(pred_readable, unreadable)
    pred_pair_set = set(pred_pairs)
    accepted_pairs = _readable_pairs(accepted_readable, unreadable)
    matched = 0
    absolute_ms = 0.0
    bad = 0
    for j in range(len(pred_readable) - 1):
        if idx[j] < 0 or idx[j + 1] != idx[j] + 1:
            continue
        a, b = int(pred_readable[j]), int(pred_readable[j + 1])
        if (a, b) not in pred_pair_set:
            continue
        ra, rb = int(ref_readable[idx[j]]), int(ref_readable[idx[j + 1]])
        if (ra, rb) not in ref_pair_set:
            continue
        matched += 1
        error = abs((b - a) - (rb - ra)) * 1000 / fs
        absolute_ms += error
        if error > 50:
            bad += 1
    proposed = len(pred_pairs)
    accepted_count = len(accepted_pairs)
    reference = len(ref_pairs)
    counts = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "proposed": proposed,
        "accepted": accepted_count,
        "matched": matched,
        "reference": reference,
        "absolute_ms": absolute_ms,
        "bad": bad,
    }
    wrong_num = bad + accepted_count - matched if complete else None
    wrong_den = accepted_count if complete else None
    metrics = {
        "se": _metric(tp, len(ref_readable)),
        "ppv": _metric(tp, len(pred_readable)),
        "f1": _metric(2 * tp, len(pred_readable) + len(ref_readable)),
        "mae": _metric(absolute_ms, matched),
        "over50": _metric(bad, matched),
        "coverage": _metric(matched, reference),
        "retained": _metric(accepted_count, proposed),
        "wrong": _metric(wrong_num, wrong_den),
    }
    return {"counts": counts, "metrics": metrics}


def _aggregate_window_metrics(
    per_window: Sequence[dict[str, Any]], complete: bool
) -> dict[str, Any]:
    if not per_window:
        return {"counts": {}, "metrics": {}}
    counts = {
        name: sum(window["counts"][name] for window in per_window)
        for name in per_window[0]["counts"]
    }
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    accepted = counts["accepted"]
    matched = counts["matched"]
    reference = counts["reference"]
    proposed = counts["proposed"]
    absolute_ms = counts["absolute_ms"]
    bad = counts["bad"]
    wrong_num = bad + accepted - matched if complete else None
    wrong_den = accepted if complete else None
    metrics = {
        "se": _metric(tp, tp + fn),
        "ppv": _metric(tp, tp + fp),
        "f1": _metric(2 * tp, 2 * tp + fp + fn),
        "mae": _metric(absolute_ms, matched),
        "over50": _metric(bad, matched),
        "coverage": _metric(matched, reference),
        "retained": _metric(accepted, proposed),
        "wrong": _metric(wrong_num, wrong_den),
    }
    return {"counts": counts, "metrics": metrics}


def evaluate_review(
    labels: Mapping[str, Label | Mapping[str, Any]] | None,
    windows: Mapping[str, Mapping[str, Any]],
    signals: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    *,
    proposals: Mapping[str, Mapping[str, Any]] | None = None,
    methods: Sequence[str] | None = None,
    tolerance_ms: float = 100.0,
    complete: bool = True,
    key: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Сопоставляет метки с предложениями методов и считает метрики.

    Без меток возвращает labels_available=False и статус «нет оценки».
    proposals: window_id -> method -> peaks или {"peaks": ..., "accepted": ...}.
    Если proposals не заданы, пики считаются доступными детекторами.
    """
    if not labels:
        return {
            "labels_available": False,
            "status": "нет оценки",
            "windows": 0,
            "methods": {},
        }
    parsed = {wid: _as_label(value) for wid, value in labels.items()}
    if proposals is None:
        from . import detection

        if methods is None:
            methods = [m for m in ("xqrs", "neurokit") if m in detection.METHODS]
        else:
            methods = list(methods)
        for method in methods:
            if method not in detection.METHODS:
                if method == "v2":
                    try:
                        import vkr.interval_rejection  # noqa: F401
                    except ImportError as exc:
                        raise ValueError(
                            "v2 браковщик недоступен: нет vkr.interval_rejection"
                        ) from exc
                    raise ValueError("v2 передавайте через proposals с полем accepted")
                raise ValueError(f"метод {method} недоступен")
        if signals is None:
            raise ValueError("для расчёта предложений нужны сигналы")
        computed: dict[str, dict[str, dict[str, Any]]] = {}
        for window_id in parsed:
            if window_id not in signals:
                raise ValueError(f"нет сигнала для окна {window_id}")
            fs = int(windows[window_id]["fs"])
            ecg = np.asarray(signals[window_id]["ecg"], dtype=float)
            computed[window_id] = {}
            for method in methods:
                peaks = detection.detect(ecg, fs, method)
                computed[window_id][method] = {
                    "peaks": tuple(int(p) for p in peaks),
                    "accepted": tuple(int(p) for p in peaks),
                }
        proposals = computed
    else:
        if methods is None:
            found: set[str] = set()
            for by_method in proposals.values():
                found.update(by_method)
            methods = sorted(found)
        else:
            methods = list(methods)
    result_methods: dict[str, Any] = {}
    for method in methods:
        per_window: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        for window_id in sorted(parsed):
            label = parsed[window_id]
            if window_id not in proposals or method not in proposals[window_id]:
                raise ValueError(
                    f"нет предложений метода {method} для окна {window_id}"
                )
            proposal = proposals[window_id][method]
            if isinstance(proposal, Mapping):
                peaks = np.asarray(proposal.get("peaks", ()), dtype=int)
                accepted = np.asarray(
                    proposal.get("accepted", proposal.get("peaks", ())), dtype=int
                )
            else:
                peaks = np.asarray(proposal, dtype=int)
                accepted = peaks
            fs = int(windows[window_id]["fs"])
            metrics = _window_metrics(
                np.asarray(label.peaks, dtype=int),
                peaks,
                accepted,
                label.unreadable,
                fs,
                tolerance_ms,
                complete,
            )
            per_window.append(metrics)
            row: dict[str, Any] = {"window_id": window_id, **metrics}
            if key is not None and window_id in key:
                row["source"] = dict(key[window_id])
            rows.append(row)
        aggregate = _aggregate_window_metrics(per_window, complete)
        result_methods[method] = {
            "counts": aggregate["counts"],
            "metrics": aggregate["metrics"],
            "per_window": rows,
        }
    return {
        "labels_available": True,
        "status": "ok",
        "windows": len(parsed),
        "methods": result_methods,
    }
