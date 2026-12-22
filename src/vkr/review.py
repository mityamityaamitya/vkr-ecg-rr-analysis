"""Обезличенный локальный набор окон для ручной проверки и оценка по меткам.

Набор строится из сохранённых окон шумового эксперимента: стратифицированно
по split/category/third, с фиксированным seed. Обезличенный файл не содержит
patient/record/segment/координат; соответствие window_id -> исходные координаты
хранится только в локальном key.csv. Предложения методов в шаблон не попадают.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import data as data_mod
from .evaluation import match
from .sampling import load_catalog

try:
    import fcntl
except ImportError:  # Windows и другие ОС без fcntl
    fcntl = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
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
OPTIONAL_LABEL_COLUMNS = ["fs", "label_version", "status"]
SESSION_LABEL_COLUMNS = [*LABEL_COLUMNS, *OPTIONAL_LABEL_COLUMNS]
LABEL_VERSION = "review-session-1"
STATUS_UNFINISHED = "unfinished"
STATUS_COMPLETED_NO_PEAKS = "completed_no_peaks"
STATUS_UNREADABLE = "unreadable"
STATUS_COMPLETED = "completed"
STATUSES = (
    STATUS_UNFINISHED,
    STATUS_COMPLETED_NO_PEAKS,
    STATUS_UNREADABLE,
    STATUS_COMPLETED,
)
FINISHED_STATUSES = (
    STATUS_COMPLETED_NO_PEAKS,
    STATUS_UNREADABLE,
    STATUS_COMPLETED,
)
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
DECISIONS = ("accept", "review", "reject")
GAP_DECISION = "gap"
DECISION_TOKENS = (*DECISIONS, GAP_DECISION)
PROPOSAL_COLUMNS = [
    "window_id",
    "method",
    "peaks",
    "accepted",
    "decisions",
    "accepted_pairs",
    "has_decisions",
]
COUNT_KEYS = (
    "tp",
    "fp",
    "fn",
    "proposed",
    "accepted",
    "review",
    "rejected",
    "gaps",
    "reference_gaps",
    "matched",
    "reference",
    "absolute_ms",
    "bad",
    "unmatched_accepted",
    "detector_matched",
    "detector_bad",
)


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
    fs: int | None = None
    label_version: str = ""
    status: str = ""


def _rel_path(path: Path | str, root: Path = ROOT) -> str:
    """Относительный путь от корня code для манифестов и отчётов."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return os.path.relpath(resolved, root.resolve())


def _seed_int(seed: int, *parts: Any) -> int:
    text = "/".join(str(v) for v in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path | str) -> str:
    """SHA-256 содержимого файла."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_write(
    path: Path, write: Callable[[Any], None], *, newline: str | None = None
) -> None:
    """Атомарная запись: временный файл в том же каталоге + fsync + os.replace.

    При ошибке временный файл удаляется, целевой файл не изменяется.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]):
    def write(stream: Any) -> None:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    _atomic_write(path, write, newline="")


def write_text_atomic(path: Path | str, text: str) -> None:
    """Атомарно записывает текст в файл (временный файл + fsync + os.replace)."""
    target = Path(path)

    def write(stream: Any) -> None:
        stream.write(text)

    _atomic_write(target, write)


@contextlib.contextmanager
def file_lock(path: Path | str):
    """Исключительная блокировка на отдельном lock-файле рядом с целевым.

    На системах без ``fcntl`` (например, Windows) блокировка не применяется —
    атомарная запись остаётся защитой от повреждённых файлов.
    """
    if fcntl is None:
        yield
        return
    target = Path(path)
    lock_path = target.with_name(f"{target.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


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
            "windows": _rel_path(out_dir / "windows.csv"),
            "key": _rel_path(out_dir / "key.csv"),
            "signals": _rel_path(signals_path) if read_signal else None,
            "labels_template": _rel_path(out_dir / "labels_template.csv"),
            "labels_reviewer2_template": _rel_path(
                out_dir / "labels_reviewer2_template.csv"
            ),
            "summary": _rel_path(out_dir / "summary.json"),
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
    только при allow_empty=True.

    Старый формат без колонок fs/label_version/status читается как раньше.
    Новый формат сессии хранит эти поля; строка со status=unfinished
    считается черновиком и может иметь пустой action.
    """
    path = Path(path)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("пустой файл разметки")
        fieldnames = list(reader.fieldnames)
        missing = [name for name in LABEL_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(f"в разметке нет колонок: {', '.join(missing)}")
        rows = list(reader)
    has_fs = "fs" in fieldnames
    has_version = "label_version" in fieldnames
    has_status = "status" in fieldnames
    labels: dict[str, Label] = {}
    for line_no, row in enumerate(rows, start=2):
        window_id = str(row.get("window_id", "")).strip()
        if not window_id:
            raise ValueError(f"строка {line_no}: пустой window_id")
        if window_id in labels:
            raise ValueError(f"строка {line_no}: повтор window_id {window_id}")
        status = str(row.get("status", "")).strip().lower() if has_status else ""
        if status and status not in STATUSES:
            raise ValueError(
                f"строка {line_no}: status должен быть одним из {', '.join(STATUSES)}"
            )
        filled = any(
            str(row.get(name, "")).strip()
            for name in (
                "reviewer",
                "peaks",
                "unreadable_start",
                "unreadable_end",
                "action",
                "notes",
                "status",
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
        fs: int | None = None
        if has_fs:
            fs_text = str(row.get("fs", "")).strip()
            if fs_text:
                try:
                    fs = int(fs_text)
                except ValueError as exc:
                    raise ValueError(
                        f"строка {line_no} ({window_id}): fs должен быть целым"
                    ) from exc
                if fs <= 0:
                    raise ValueError(
                        f"строка {line_no} ({window_id}): fs должен быть > 0"
                    )
                if windows is not None and fs != int(windows[window_id]["fs"]):
                    raise ValueError(
                        f"строка {line_no} ({window_id}): fs {fs} не совпадает "
                        f"с окном {int(windows[window_id]['fs'])}"
                    )
        label_version = str(row.get("label_version", "")).strip() if has_version else ""
        action = str(row.get("action", "")).strip().lower()
        if status == STATUS_UNFINISHED:
            if action and action not in ACTIONS:
                raise ValueError(
                    f"строка {line_no}: action должен быть одним из "
                    f"{', '.join(ACTIONS)}"
                )
        elif action not in ACTIONS:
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
        if status == STATUS_UNREADABLE and not unreadable:
            raise ValueError(
                f"строка {line_no} ({window_id}): status=unreadable без границ участка"
            )
        if status == STATUS_COMPLETED and not peaks:
            raise ValueError(
                f"строка {line_no} ({window_id}): status=completed без пиков"
            )
        if status == STATUS_COMPLETED_NO_PEAKS and peaks:
            raise ValueError(
                f"строка {line_no} ({window_id}): status=completed_no_peaks с пиками"
            )
        if status == STATUS_UNREADABLE and peaks:
            raise ValueError(
                f"строка {line_no} ({window_id}): status=unreadable с пиками"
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
            fs=fs,
            label_version=label_version,
            status=status,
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
        "fs": "" if label.fs is None else label.fs,
        "label_version": label.label_version,
        "status": label.status,
    }


def write_labels(
    path: Path | str,
    labels: Mapping[str, Label],
    *,
    extended: bool | None = None,
) -> None:
    """Пишет CSV разметки. Старые метки без fs/версии/статуса сохраняются
    в прежнем формате; метки сессии — с опциональными колонками."""
    if extended is None:
        extended = any(
            label.fs is not None or label.label_version or label.status
            for label in labels.values()
        )
    fields = SESSION_LABEL_COLUMNS if extended else LABEL_COLUMNS
    rows = [label_to_row(labels[wid]) for wid in sorted(labels)]
    _write_csv(Path(path), rows, fields)


def _as_label(value: Label | Mapping[str, Any]) -> Label:
    if isinstance(value, Label):
        return value
    fs_raw = value.get("fs")
    fs: int | None = None
    if fs_raw is not None and str(fs_raw).strip() != "":
        try:
            fs = int(str(fs_raw).strip())
        except ValueError as exc:
            raise ValueError(f"fs должен быть целым: {fs_raw!r}") from exc
    corrected_raw = value.get("corrected", False)
    if isinstance(corrected_raw, bool):
        corrected = corrected_raw
    elif corrected_raw is None:
        corrected = False
    else:
        corrected = _parse_bool(corrected_raw)
    unreadable_raw = value.get("unreadable", ())
    if isinstance(unreadable_raw, str):
        unreadable: tuple[tuple[int, int], ...] = ()
    else:
        unreadable = tuple((int(start), int(end)) for start, end in unreadable_raw)
    return Label(
        window_id=str(value["window_id"]),
        reviewer=str(value.get("reviewer", "")),
        peaks=_coerce_peaks(value.get("peaks", ())),
        unreadable=unreadable,
        corrected=corrected,
        action=str(value.get("action", "")).strip().lower(),
        notes=str(value.get("notes", "")),
        fs=fs,
        label_version=str(value.get("label_version", "")),
        status=str(value.get("status", "")).strip().lower(),
    )


def normalized_status(label: Label) -> str:
    """Статус окна с нормализацией старого CSV без колонки status."""
    if label.status:
        return label.status
    if label.action == "unreadable":
        return STATUS_UNREADABLE
    if label.peaks:
        return STATUS_COMPLETED
    return STATUS_COMPLETED_NO_PEAKS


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
            status_a = normalized_status(a)
            status_b = normalized_status(b)
            if status_a == STATUS_UNFINISHED or status_b == STATUS_UNFINISHED:
                reasons.append("unfinished")
            elif status_a != status_b:
                reasons.append("status")
            if a.fs is not None and b.fs is not None and a.fs != b.fs:
                reasons.append("fs")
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


def _validate_peaks(values: Iterable[int]) -> tuple[int, ...]:
    peaks = tuple(int(p) for p in values)
    if any(p < 0 for p in peaks):
        raise ValueError("отсчёты пиков не могут быть отрицательными")
    if any(b <= a for a, b in zip(peaks, peaks[1:])):
        raise ValueError("пики должны быть строго возрастающими без дубликатов")
    return peaks


def _coerce_peaks(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return parse_peaks(value)
    return _validate_peaks(value)


def _validate_decisions_tokens(tokens: Sequence[str], n_pairs: int) -> tuple[str, ...]:
    values = tuple(str(token).strip().lower() for token in tokens)
    if len(values) != n_pairs:
        raise ValueError(
            f"число решений {len(values)} не совпадает с числом пар "
            f"соседних пиков {n_pairs}"
        )
    for value in values:
        if value not in DECISION_TOKENS:
            raise ValueError(
                f"решение должно быть одним из {', '.join(DECISION_TOKENS)}: {value!r}"
            )
    return values


def _parse_decisions(text: str, n_pairs: int) -> tuple[str, ...]:
    tokens = [part for part in text.replace(",", " ").replace(";", " ").split() if part]
    return _validate_decisions_tokens(tokens, n_pairs)


def _coerce_decisions(value: Any, n_pairs: int) -> tuple[str, ...]:
    if isinstance(value, str):
        return _parse_decisions(value, n_pairs)
    return _validate_decisions_tokens(list(value), n_pairs)


def _validate_accepted(peaks: Sequence[int], accepted: Sequence[int]) -> None:
    peak_set = set(int(p) for p in peaks)
    for peak in accepted:
        if int(peak) not in peak_set:
            raise ValueError(f"принятый пик {peak} отсутствует в peaks")


def accepted_peaks_from_decisions(
    peaks: Sequence[int], decisions: Sequence[str]
) -> tuple[int, ...]:
    """Пики, входящие в принятые пары соседних пиков."""
    peak_values = _validate_peaks(peaks)
    decision_values = _validate_decisions_tokens(
        decisions, max(0, len(peak_values) - 1)
    )
    accepted: set[int] = set()
    for (a, b), decision in zip(zip(peak_values, peak_values[1:]), decision_values):
        if decision == "accept":
            accepted.add(a)
            accepted.add(b)
    return tuple(p for p in peak_values if p in accepted)


def decisions_from_accepted(
    peaks: Sequence[int], accepted: Sequence[int]
) -> tuple[str, ...]:
    """Восстанавливает решения по парам из старого списка принятых пиков."""
    peak_values = _validate_peaks(peaks)
    accepted_values = _validate_peaks(accepted)
    _validate_accepted(peak_values, accepted_values)
    accepted_set = set(accepted_values)
    return tuple(
        "accept" if a in accepted_set and b in accepted_set else "reject"
        for a, b in zip(peak_values, peak_values[1:])
    )


def _unique_decisions_from_accepted(
    peaks: Sequence[int], accepted: Sequence[int]
) -> tuple[str, ...] | None:
    """Единственный набор решений по парам для старого списка принятых пиков.

    Возвращает ``None``, если список концов принятых пар допускает несколько
    наборов решений (например, ``50 130 210 290`` — это и ``accept reject
    accept``, и ``accept accept accept``) или не восстанавливается вовсе.
    """
    peak_values = _validate_peaks(peaks)
    accepted_values = _validate_peaks(accepted)
    _validate_accepted(peak_values, accepted_values)
    n_peaks = len(peak_values)
    if n_peaks <= 1:
        return () if not accepted_values else None
    accepted_set = set(accepted_values)
    required = [peak in accepted_set for peak in peak_values]
    # dp[prev_selected] = (число решений, путь), число решений ограничено 2.
    dp: dict[int, tuple[int, tuple[bool, ...]]] = {0: (1, ())}
    for index in range(n_peaks):
        next_dp: dict[int, tuple[int, tuple[bool, ...]]] = {}
        choices = (0, 1) if index < n_peaks - 1 else (0,)
        for prev_selected, (count, path) in dp.items():
            for next_selected in choices:
                covered = bool(prev_selected or next_selected)
                if covered != required[index]:
                    continue
                new_path = (
                    path + (bool(next_selected),) if index < n_peaks - 1 else path
                )
                old_count = next_dp.get(next_selected, (0, ()))[0]
                new_count = min(2, old_count + count)
                if new_count == 1:
                    next_dp[next_selected] = (1, new_path)
                else:
                    next_dp[next_selected] = (2, ())
        dp = next_dp
        if not dp:
            return None
    count, path = dp.get(0, (0, ()))
    if count != 1:
        return None
    return tuple("accept" if selected else "reject" for selected in path)


def parse_accepted_pairs(
    text: str | None, peaks: Sequence[int]
) -> tuple[tuple[int, int], ...]:
    """Разбирает принятые пары соседних пиков вида ``50-130;210-290``."""
    peak_values = _validate_peaks(peaks)
    valid_pairs = set(zip(peak_values, peak_values[1:]))
    if text is None or not str(text).strip():
        return ()
    pairs: list[tuple[int, int]] = []
    for token in str(text).replace(",", ";").split(";"):
        token = token.strip()
        if not token:
            continue
        if "-" not in token:
            raise ValueError(f"пара должна иметь вид a-b: {token!r}")
        left, right = token.split("-", 1)
        try:
            pair = (int(left), int(right))
        except ValueError as exc:
            raise ValueError(f"пара должна состоять из целых: {token!r}") from exc
        if pair not in valid_pairs:
            raise ValueError(f"пара {pair} не является соседними пиками")
        pairs.append(pair)
    if len(set(pairs)) != len(pairs):
        raise ValueError("принятые пары повторяются")
    return tuple(pairs)


def format_accepted_pairs(peaks: Sequence[int], decisions: Sequence[str]) -> str:
    peak_values = _validate_peaks(peaks)
    decision_values = _validate_decisions_tokens(
        decisions, max(0, len(peak_values) - 1)
    )
    return ";".join(
        f"{a}-{b}"
        for (a, b), decision in zip(zip(peak_values, peak_values[1:]), decision_values)
        if decision == "accept"
    )


def _normalize_proposal(
    proposal: Mapping[str, Any] | Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...] | None, bool]:
    if isinstance(proposal, Mapping):
        peaks = _coerce_peaks(proposal.get("peaks", ()))
        has_flag = proposal.get("has_decisions")
        decisions_raw = proposal.get("decisions")
        accepted_raw = proposal.get("accepted")
        accepted_pairs_raw = proposal.get("accepted_pairs")
        if has_flag is False:
            return peaks, (), None, False
        if decisions_raw is not None:
            decisions = _coerce_decisions(decisions_raw, max(0, len(peaks) - 1))
            expected_accepted = accepted_peaks_from_decisions(peaks, decisions)
            if accepted_raw is not None:
                accepted_given = _coerce_peaks(accepted_raw)
                _validate_accepted(peaks, accepted_given)
                if accepted_given != expected_accepted:
                    raise ValueError("accepted не совпадает с decisions")
            if accepted_pairs_raw is not None:
                pairs = parse_accepted_pairs(accepted_pairs_raw, peaks)
                expected_pairs = tuple(
                    (a, b)
                    for (a, b), decision in zip(zip(peaks, peaks[1:]), decisions)
                    if decision == "accept"
                )
                if pairs != expected_pairs:
                    raise ValueError("accepted_pairs не совпадает с decisions")
            return peaks, expected_accepted, decisions, True
        if accepted_pairs_raw is not None:
            pairs = parse_accepted_pairs(accepted_pairs_raw, peaks)
            pair_set = set(pairs)
            decisions = tuple(
                "accept" if (a, b) in pair_set else "reject"
                for a, b in zip(peaks, peaks[1:])
            )
            expected_accepted = accepted_peaks_from_decisions(peaks, decisions)
            if accepted_raw is not None:
                accepted_given = _coerce_peaks(accepted_raw)
                _validate_accepted(peaks, accepted_given)
                if accepted_given != expected_accepted:
                    raise ValueError("accepted не совпадает с accepted_pairs")
            return peaks, expected_accepted, decisions, True
        if accepted_raw is not None:
            accepted_given = _coerce_peaks(accepted_raw)
            _validate_accepted(peaks, accepted_given)
            decisions = decisions_from_accepted(peaks, accepted_given)
            accepted = accepted_peaks_from_decisions(peaks, decisions)
            if accepted != accepted_given:
                # Старый формат неоднозначен: список пиков не восстанавливает
                # пары (например, 50 210 или 50 130 290). Не выдаём его за
                # результат фильтрации.
                return peaks, (), None, False
            return peaks, accepted, decisions, True
        if has_flag is True:
            if len(peaks) <= 1:
                return peaks, (), (), True
            raise ValueError("нет решений фильтра для пар соседних пиков")
        return peaks, (), None, False
    peaks = _coerce_peaks(proposal)
    return peaks, (), None, False


def load_proposals(path: Path | str) -> dict[str, dict[str, dict[str, Any]]]:
    """CSV предложений: window_id, method, peaks, accepted, decisions, accepted_pairs.

    ``decisions`` — явные решения по парам соседних пиков (accept/review/reject/gap).
    ``accepted_pairs`` — необязательный список принятых пар ``a-b;c-d``.
    Старый формат без ``decisions`` читается по ``accepted`` (списку пиков),
    но только если список однозначно восстанавливает пары; иначе файл
    считается неоднозначным и решений фильтра нет. Пустой ``accepted`` без
    ``decisions`` означает отсутствие решений фильтра, а не то, что приняты
    все пики. Пустая колонка ``accepted_pairs`` в новом формате — явный ноль
    принятых пар (если строка не помечена ``has_decisions=false``).
    """
    path = Path(path)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError("пустой файл предложений: нет методов")
    has_decisions_column = "decisions" in fieldnames
    has_accepted_pairs_column = "accepted_pairs" in fieldnames
    has_has_decisions_column = "has_decisions" in fieldnames
    proposals: dict[str, dict[str, dict[str, Any]]] = {}
    for line_no, row in enumerate(rows, start=2):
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
            accepted_text = str(row.get("accepted") or "").strip()
            decisions_text = (
                str(row.get("decisions") or "").strip() if has_decisions_column else ""
            )
            accepted_pairs_text = (
                str(row.get("accepted_pairs") or "").strip()
                if has_accepted_pairs_column
                else ""
            )
            has_flag_text = (
                str(row.get("has_decisions") or "").strip()
                if has_has_decisions_column
                else ""
            )
            proposal_map: dict[str, Any] = {"peaks": peaks}
            if has_flag_text:
                proposal_map["has_decisions"] = _parse_bool(has_flag_text)
            if decisions_text:
                proposal_map["decisions"] = decisions_text
            if accepted_pairs_text:
                proposal_map["accepted_pairs"] = accepted_pairs_text
            elif (
                has_accepted_pairs_column
                and proposal_map.get("has_decisions") is not False
            ):
                # Пустая колонка accepted_pairs — явный ноль принятых пар.
                proposal_map["accepted_pairs"] = ""
            if accepted_text:
                old_accepted_only = (
                    not decisions_text
                    and not has_accepted_pairs_column
                    and not has_flag_text
                )
                if old_accepted_only:
                    accepted_given = parse_peaks(accepted_text)
                    _validate_accepted(peaks, accepted_given)
                    unique = _unique_decisions_from_accepted(peaks, accepted_given)
                    if unique is None:
                        # Старый формат неоднозначен: список концов принятых
                        # пар не восстанавливает пары. Не выдаём его за
                        # результат фильтрации.
                        proposal_map["has_decisions"] = False
                    else:
                        proposal_map["decisions"] = " ".join(unique)
                        proposal_map["accepted"] = accepted_text
                else:
                    proposal_map["accepted"] = accepted_text
            if not any(
                key in proposal_map
                for key in ("accepted", "decisions", "accepted_pairs", "has_decisions")
            ):
                if has_decisions_column and len(peaks) <= 1:
                    proposal_map["has_decisions"] = True
                else:
                    proposal_map["has_decisions"] = False
            peaks_out, accepted, decisions, has_decisions = _normalize_proposal(
                proposal_map
            )
        except ValueError as exc:
            raise ValueError(f"строка {line_no}: {exc}") from exc
        proposals.setdefault(window_id, {})[method] = {
            "peaks": peaks_out,
            "accepted": accepted,
            "decisions": decisions,
            "has_decisions": has_decisions,
        }
    return proposals


def proposal_to_row(
    window_id: str, method: str, proposal: Mapping[str, Any] | Sequence[int]
) -> dict[str, Any]:
    peaks, accepted, decisions, has_decisions = _normalize_proposal(proposal)
    return {
        "window_id": window_id,
        "method": method,
        "peaks": format_peaks(peaks),
        "accepted": format_peaks(accepted) if has_decisions else "",
        "decisions": " ".join(decisions) if decisions is not None else "",
        "accepted_pairs": (
            format_accepted_pairs(peaks, decisions) if decisions is not None else ""
        ),
        "has_decisions": "true" if has_decisions else "false",
    }


def write_proposals(
    path: Path | str, proposals: Mapping[str, Mapping[str, Any]]
) -> None:
    rows: list[dict[str, Any]] = []
    for window_id in sorted(proposals):
        for method in sorted(proposals[window_id]):
            rows.append(
                proposal_to_row(window_id, method, proposals[window_id][method])
            )
    _write_csv(Path(path), rows, PROPOSAL_COLUMNS)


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


def _pair_readable(start: int, end: int, unreadable: Sequence[tuple[int, int]]) -> bool:
    if _in_unreadable(start, unreadable) or _in_unreadable(end, unreadable):
        return False
    return not _overlaps_unreadable(start, end, unreadable)


def _sum_counts(counts_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {key: 0 for key in COUNT_KEYS}
    total["absolute_ms"] = 0.0
    for counts in counts_list:
        for key in COUNT_KEYS:
            value = counts.get(key, 0)
            if key == "absolute_ms":
                total[key] += float(value)
            else:
                total[key] += int(value)
    return total


def _metrics_from_counts(
    counts: Mapping[str, Any],
    complete: bool,
    *,
    include_peak_metrics: bool = True,
) -> dict[str, dict[str, Any]]:
    tp = int(counts.get("tp", 0))
    fp = int(counts.get("fp", 0))
    fn = int(counts.get("fn", 0))
    proposed = int(counts.get("proposed", 0))
    accepted = int(counts.get("accepted", 0))
    review = int(counts.get("review", 0))
    rejected = int(counts.get("rejected", 0))
    matched = int(counts.get("matched", 0))
    reference = int(counts.get("reference", 0))
    absolute_ms = float(counts.get("absolute_ms", 0.0))
    bad = int(counts.get("bad", 0))
    detector_matched = int(counts.get("detector_matched", matched))
    detector_bad = int(counts.get("detector_bad", 0))
    unmatched = accepted - matched
    wrong_num = bad + unmatched if complete else None
    wrong_den = accepted if complete else None
    retained = _metric(accepted, proposed)
    correct_before = detector_matched - detector_bad
    correct_after = matched - bad
    metrics: dict[str, dict[str, Any]] = {
        "mae": _metric(absolute_ms, matched),
        "over50": _metric(bad, matched),
        "coverage": _metric(matched, reference),
        "retained": retained,
        "retained_detector": _metric(matched, detector_matched),
        "lost_matched": _metric(detector_matched - matched, detector_matched),
        "lost_correct": _metric(correct_before - correct_after, correct_before),
        "wrong": _metric(wrong_num, wrong_den),
        "accepted_share": retained,
        "review_share": _metric(review, proposed),
        "reject_share": _metric(rejected, proposed),
        "unmatched_accepted_share": _metric(unmatched, accepted),
    }
    if include_peak_metrics:
        return {
            "se": _metric(tp, tp + fn),
            "ppv": _metric(tp, tp + fp),
            "f1": _metric(2 * tp, 2 * tp + fp + fn),
            **metrics,
        }
    return metrics


def _window_metrics(
    ref: np.ndarray,
    pred: np.ndarray,
    decisions: Sequence[str] | None,
    unreadable: Sequence[tuple[int, int]],
    fs: int,
    tolerance_ms: float,
    complete: bool,
) -> dict[str, Any]:
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    if decisions is not None:
        decisions = _validate_decisions_tokens(decisions, max(0, len(pred) - 1))
    ref_readable_idx = [
        i for i, p in enumerate(ref) if not _in_unreadable(int(p), unreadable)
    ]
    pred_readable_idx = [
        i for i, p in enumerate(pred) if not _in_unreadable(int(p), unreadable)
    ]
    ref_readable = ref[ref_readable_idx]
    pred_readable = pred[pred_readable_idx]
    tol = tolerance_ms * fs / 1000
    idx_readable = match(ref_readable, pred_readable, tol)
    tp = int((idx_readable >= 0).sum())
    fp = len(pred_readable) - tp
    fn = len(ref_readable) - tp
    pred_to_ref: dict[int, int] = {}
    for j, orig_i in enumerate(pred_readable_idx):
        r = int(idx_readable[j])
        pred_to_ref[orig_i] = ref_readable_idx[r] if r >= 0 else -1
    ref_pair_indices = {
        (i, i + 1)
        for i in range(len(ref) - 1)
        if _pair_readable(int(ref[i]), int(ref[i + 1]), unreadable)
    }
    reference = len(ref_pair_indices)
    reference_gaps = max(0, len(ref) - 1) - reference
    proposed = 0
    gaps = 0
    detector_matched = 0
    detector_abs = 0.0
    detector_bad = 0
    accepted = 0
    review = 0
    rejected = 0
    filtered_matched = 0
    filtered_abs = 0.0
    filtered_bad = 0
    for i in range(len(pred) - 1):
        a, b = int(pred[i]), int(pred[i + 1])
        decision = decisions[i] if decisions is not None else None
        if decision == GAP_DECISION:
            gaps += 1
            continue
        if not _pair_readable(a, b, unreadable):
            gaps += 1
            continue
        proposed += 1
        ri = pred_to_ref.get(i, -1)
        rj = pred_to_ref.get(i + 1, -1)
        matched_pair = ri >= 0 and rj == ri + 1 and (ri, rj) in ref_pair_indices
        error = 0.0
        if matched_pair:
            error = abs((b - a) - (int(ref[rj]) - int(ref[ri]))) * 1000 / fs
            detector_matched += 1
            detector_abs += error
            if error > 50:
                detector_bad += 1
        if decisions is not None:
            if decision == "accept":
                accepted += 1
                if matched_pair:
                    filtered_matched += 1
                    filtered_abs += error
                    if error > 50:
                        filtered_bad += 1
            elif decision == "review":
                review += 1
            else:
                rejected += 1
    detector_counts = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "proposed": proposed,
        "accepted": proposed,
        "review": 0,
        "rejected": 0,
        "gaps": gaps,
        "reference_gaps": reference_gaps,
        "matched": detector_matched,
        "reference": reference,
        "absolute_ms": detector_abs,
        "bad": detector_bad,
        "unmatched_accepted": proposed - detector_matched,
        "detector_matched": detector_matched,
        "detector_bad": detector_bad,
    }
    detector = {
        "counts": detector_counts,
        "metrics": _metrics_from_counts(detector_counts, complete),
    }
    if decisions is None:
        filtered: dict[str, Any] = {
            "has_decisions": False,
            "status": "нет решений фильтра",
            "peak_metrics_source": "detector",
            "counts": {},
            "metrics": {},
        }
    else:
        filtered_counts = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "proposed": proposed,
            "accepted": accepted,
            "review": review,
            "rejected": rejected,
            "gaps": gaps,
            "reference_gaps": reference_gaps,
            "matched": filtered_matched,
            "reference": reference,
            "absolute_ms": filtered_abs,
            "bad": filtered_bad,
            "unmatched_accepted": accepted - filtered_matched,
            "detector_matched": detector_matched,
            "detector_bad": detector_bad,
        }
        filtered = {
            "has_decisions": True,
            "status": "ok",
            "peak_metrics_source": "detector",
            "counts": filtered_counts,
            "metrics": _metrics_from_counts(
                filtered_counts, complete, include_peak_metrics=False
            ),
        }
    return {"detector": detector, "filtered": filtered}


def _aggregate_window_metrics(
    per_window: Sequence[dict[str, Any]], complete: bool
) -> dict[str, Any]:
    if not per_window:
        return {
            "detector": {"counts": {}, "metrics": {}},
            "filtered": {
                "has_decisions": False,
                "status": "нет оценки",
                "peak_metrics_source": "detector",
                "counts": {},
                "metrics": {},
                "windows_with_decisions": 0,
                "windows_without_decisions": 0,
            },
        }
    detector_counts = _sum_counts(
        [window["detector"]["counts"] for window in per_window]
    )
    detector = {
        "counts": detector_counts,
        "metrics": _metrics_from_counts(detector_counts, complete),
    }
    with_decisions = [
        window for window in per_window if window["filtered"]["has_decisions"]
    ]
    without_decisions = len(per_window) - len(with_decisions)
    if not with_decisions:
        filtered: dict[str, Any] = {
            "has_decisions": False,
            "status": "нет решений фильтра",
            "peak_metrics_source": "detector",
            "counts": {},
            "metrics": {},
            "windows_with_decisions": 0,
            "windows_without_decisions": without_decisions,
        }
    else:
        filtered_counts = _sum_counts(
            [window["filtered"]["counts"] for window in with_decisions]
        )
        filtered = {
            "has_decisions": True,
            "status": "частичный агрегат" if without_decisions else "ok",
            "peak_metrics_source": "detector",
            "counts": filtered_counts,
            "metrics": _metrics_from_counts(
                filtered_counts, complete, include_peak_metrics=False
            ),
            "windows_with_decisions": len(with_decisions),
            "windows_without_decisions": without_decisions,
        }
    return {"detector": detector, "filtered": filtered}


def label_coverage(
    labels: Mapping[str, Label | Mapping[str, Any]],
    windows: Mapping[str, Mapping[str, Any]],
    *,
    disputed_windows: Sequence[str] = (),
) -> dict[str, Any]:
    """Сводка полноты разметки: завершённые, незавершённые, недостающие окна."""
    parsed = {wid: _as_label(value) for wid, value in labels.items()}
    for window_id, label in parsed.items():
        if label.status and label.status not in STATUSES:
            raise ValueError(f"окно {window_id}: недопустимый status {label.status!r}")
    unfinished = sorted(
        wid for wid, label in parsed.items() if label.status == STATUS_UNFINISHED
    )
    finished = {wid: label for wid, label in parsed.items() if wid not in unfinished}
    missing = sorted(set(windows) - set(parsed))
    return {
        "finished": finished,
        "missing_windows": missing,
        "unfinished_windows": unfinished,
        "disputed_windows": sorted(str(wid) for wid in disputed_windows),
    }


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

    Оцениваются только завершённые окна; незавершённые и недостающие окна
    перечисляются в ``unfinished_windows`` и ``missing_windows``. Если
    завершённых окон нет, возвращается labels_available=False и статус
    «ожидается разметка». proposals: window_id -> method -> peaks или словарь
    с полями peaks, accepted/decisions/accepted_pairs и has_decisions. Решения
    по парам соседних пиков (accept/review/reject/gap) имеют приоритет над
    списком accepted. Если решений фильтра нет, блок filtered не подменяется
    всеми пиками.
    """
    if not labels:
        return {
            "labels_available": False,
            "status": "ожидается разметка",
            "windows": 0,
            "windows_labeled": 0,
            "windows_total": len(windows),
            "missing_windows": sorted(windows),
            "unfinished_windows": [],
            "methods": {},
        }
    coverage = label_coverage(labels, windows)
    parsed: dict[str, Label] = coverage["finished"]
    missing = coverage["missing_windows"]
    unfinished = coverage["unfinished_windows"]
    if not parsed:
        return {
            "labels_available": False,
            "status": "ожидается разметка",
            "windows": 0,
            "windows_labeled": 0,
            "windows_total": len(windows),
            "missing_windows": missing,
            "unfinished_windows": unfinished,
            "methods": {},
        }
    for window_id in parsed:
        if window_id not in windows:
            raise ValueError(f"неизвестное окно {window_id}")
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
                    "decisions": None,
                    "has_decisions": False,
                }
        proposals = computed
    else:
        if not proposals:
            raise ValueError("нет предложений методов")
        if methods is None:
            found: set[str] = set()
            for by_method in proposals.values():
                found.update(by_method)
            methods = sorted(found)
        else:
            methods = list(methods)
        if not methods:
            raise ValueError("нет методов в предложениях")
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
            peak_values, _accepted, decisions, _has_decisions = _normalize_proposal(
                proposal
            )
            fs = int(windows[window_id]["fs"])
            metrics = _window_metrics(
                np.asarray(label.peaks, dtype=int),
                np.asarray(peak_values, dtype=int),
                decisions,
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
        filtered = aggregate["filtered"]
        result_methods[method] = {
            "has_decisions": filtered["has_decisions"],
            "status": filtered["status"],
            "peak_metrics_source": "detector",
            "counts": filtered["counts"],
            "metrics": filtered["metrics"],
            "detector": aggregate["detector"],
            "filtered": filtered,
            "per_window": rows,
        }
    status = "ok" if not missing and not unfinished else "частичная разметка"
    return {
        "labels_available": True,
        "status": status,
        "windows": len(parsed),
        "windows_labeled": len(parsed),
        "windows_total": len(windows),
        "missing_windows": missing,
        "unfinished_windows": unfinished,
        "methods": result_methods,
    }
