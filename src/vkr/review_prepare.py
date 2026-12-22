"""Подготовка слепой копии набора окон для ручной разметки.

Исходный набор не изменяется: из него копируются только безопасные поля
окон и ЭКГ в ``blind/``, а ключ соответствия и PPG выносятся в ``private/``.
Команда проверяет инварианты исходного набора и умеет проверять слепоту
готового каталога.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .manifest import collect_versions, git_head
from .next_eval import make_regular_ecg
from .review import KEY_COLUMNS, SESSION_LABEL_COLUMNS, write_text_atomic

ROOT = Path(__file__).resolve().parents[2]
BLIND_WINDOW_COLUMNS = ["window_id", "fs", "duration_s"]
MAX_ABS_SIGNAL = 100.0
FORBIDDEN_BLIND_TOKENS = (
    "patient",
    "record",
    "split",
    "category",
    "reason",
    "quality",
    "segment",
    "local_start",
    "local_stop",
    "start",
    "stop",
    "diagnosis",
    "source",
    "group",
    "auto",
    "peaks",
    "scores",
    "decisions",
    "labels",
    "label",
    "reviewer",
    "action",
    "notes",
    "corrected",
    "unreadable",
    "ppg",
    "key",
    "xqrs",
    "neurokit",
    "legacy",
    "v2",
)
INSTRUCTION_TEXT = """# Инструкция рецензенту: слепая разметка R-пиков

## Что вы видите

В каталоге `blind/` лежат только анонимные окна: `windows.csv` с полями
`window_id`, `fs`, `duration_s` и `signals.npz` с ЭКГ (`W0001_ecg` ...).
Имя записи, пациент, группа, категория качества, автоматические пики,
баллы, решения и чужие метки вам недоступны. Не пытайтесь их восстановить
и не открывайте `private/` до завершения первого прохода.

## Как отмечать R-пик

- Отмечайте вершину R-зубца — самый выраженный острый экстремум комплекса
  QRS. Если QRS отрицательный, отмечайте самый глубокий экстремум (зубец S)
  как эквивалент R.
- Не отмечайте зубцы P и T, артефакты, выбросы и шум.
- На один комплекс QRS ставьте ровно один пик. Дубликаты запрещены.
- Координаты храните в исходных отсчётах окна: `0 <= sample < round(fs * duration_s)`.
  Время в секундах равно `sample / fs`.
- Пики должны быть строго возрастающими; интервал RR считается между
  соседними пиками.

## Границы окна

- Ставьте пики только внутри окна. Не добавляйте пик за границей и не
  экстраполируйте ритм.
- Если комплекс обрезан границей окна, отмечайте только видимую вершину,
  если она читается; иначе отметьте участок как нечитаемый.
- Интервалы, пересекающие границу окна или нечитаемый участок, в оценку
  не попадают; не соединяйте соседей через пропуск.

## Сомнительные участки и нечитаемые диапазоны

- Если участок нельзя надёжно прочитать (шум, обрыв, насыщение, артефакт),
  выделите нечитаемый диапазон `[start, end)` в отсчётах. Диапазоны не
  должны пересекаться, а пики не могут попадать внутрь них.
- Не угадывайте пик в сомнительном месте: лучше отметить диапазон
  нечитаемым и написать комментарий в `notes`.
- Если нечитаемо всё окно, отметьте всё окно как нечитаемое и завершите его
  со статусом `unreadable`.

## Завершение окна

- Черновик можно сохранять в любой момент; незавершённое окно имеет статус
  `unfinished` и не участвует в расчёте.
- Завершайте окно явно:
  - `completed` — проверено, есть R-пики;
  - `completed_no_peaks` — проверено, R-пиков нет (например, ровная линия
    или только шум без читаемых комплексов);
  - `unreadable` — всё окно нечитаемо.
- Завершённые окна защищены от случайного изменения при повторном открытии.
- Если окно проверено и пиков нет, не оставляйте его незавершённым:
  завершите как `completed_no_peaks`.

## PPG и подсказки

- PPG в слепом наборе отсутствует. Сверяться с PPG (`private/ppg.npz`)
  разрешено только после завершения и сохранения первого прохода по всем
  окнам. До этого не открывайте `private/ppg.npz` и `private/key.csv`.
- Запрещены автоматические детекторы, чужие метки, подсказки интерфейса и
  любые внешние сервисы. Не передавайте сигналы, ключи и разметку третьим
  лицам.
- Два рецензента работают независимо: каждый пишет только в свой файл
  `reviewers/reviewer1/labels.csv` или `reviewers/reviewer2/labels.csv`.
  Расхождения разбираются после завершения обоих проходов.
"""


def rel_path(path: Path | str, root: Path = ROOT) -> str:
    """Относительный путь от корня code для манифестов и отчётов."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return os.path.relpath(resolved, root.resolve())


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(
    path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=list(fields), extrasaction="ignore", restval=""
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    write_text_atomic(path, buffer.getvalue())


def _write_json(path: Path, payload: Any) -> None:
    write_text_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _parse_int(value: Any, name: str) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} должно быть целым: {value!r}") from exc


def _parse_float(value: Any, name: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} должно быть числом: {value!r}") from exc


def _signal_stats(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array)
    return {
        "dtype": str(values.dtype),
        "shape": list(values.shape),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "finite": bool(np.isfinite(values).all()),
    }


def _validate_source(
    source_dir: Path, *, expected_windows: int | None
) -> dict[str, Any]:
    required = {
        "windows": source_dir / "windows.csv",
        "key": source_dir / "key.csv",
        "signals": source_dir / "signals.npz",
    }
    for path in required.values():
        if not path.exists():
            raise ValueError(f"нет файла исходного набора {path}")
    windows_rows = _read_csv(required["windows"])
    key_rows = _read_csv(required["key"])
    if not windows_rows:
        raise ValueError("в исходном наборе нет окон")
    if expected_windows is not None and len(windows_rows) != expected_windows:
        raise ValueError(
            f"ожидалось {expected_windows} окон, найдено {len(windows_rows)}"
        )
    window_ids = [str(row.get("window_id", "")).strip() for row in windows_rows]
    if any(not wid for wid in window_ids):
        raise ValueError("в windows.csv есть пустой window_id")
    if len(set(window_ids)) != len(window_ids):
        raise ValueError("в windows.csv есть повторяющиеся window_id")
    expected_ids = [f"W{i:04d}" for i in range(1, len(window_ids) + 1)]
    if window_ids != expected_ids:
        raise ValueError(
            "window_id должны идти подряд W0001..W"
            f"{len(window_ids):04d} в порядке строк"
        )
    key_ids = [str(row.get("window_id", "")).strip() for row in key_rows]
    if len(set(key_ids)) != len(key_ids):
        raise ValueError("в key.csv есть повторяющиеся window_id")
    if set(key_ids) != set(window_ids):
        raise ValueError("наборы window_id в windows.csv и key.csv не совпадают")
    if key_ids != window_ids:
        raise ValueError("порядок window_id в key.csv не совпадает с windows.csv")
    missing_key_columns = [
        name for name in KEY_COLUMNS if key_rows and name not in key_rows[0]
    ]
    if missing_key_columns:
        raise ValueError(f"в key.csv нет колонок: {', '.join(missing_key_columns)}")

    windows_by_id = {str(row["window_id"]): row for row in windows_rows}
    key_by_id = {str(row["window_id"]): row for row in key_rows}
    parsed_key: dict[str, dict[str, Any]] = {}
    for wid in window_ids:
        row = key_by_id[wid]
        fs = _parse_int(row.get("fs"), f"{wid}: fs")
        duration_s = _parse_float(row.get("duration_s"), f"{wid}: duration_s")
        segment_offset = _parse_int(row.get("segment_offset"), f"{wid}: segment_offset")
        start = _parse_int(row.get("start"), f"{wid}: start")
        stop = _parse_int(row.get("stop"), f"{wid}: stop")
        local_start = _parse_int(row.get("local_start"), f"{wid}: local_start")
        local_stop = _parse_int(row.get("local_stop"), f"{wid}: local_stop")
        if fs <= 0:
            raise ValueError(f"{wid}: fs должно быть > 0")
        if duration_s <= 0:
            raise ValueError(f"{wid}: duration_s должно быть > 0")
        if stop <= start or local_stop <= local_start:
            raise ValueError(f"{wid}: stop должен быть больше start")
        if local_start != start - segment_offset:
            raise ValueError(f"{wid}: local_start != start - segment_offset")
        if local_stop != stop - segment_offset:
            raise ValueError(f"{wid}: local_stop != stop - segment_offset")
        n_samples = int(round(fs * duration_s))
        if local_stop - local_start != n_samples or stop - start != n_samples:
            raise ValueError(
                f"{wid}: длина окна не совпадает с round(fs * duration_s) = {n_samples}"
            )
        window_row = windows_by_id[wid]
        if _parse_int(window_row.get("fs"), f"{wid}: windows.fs") != fs:
            raise ValueError(f"{wid}: fs в windows.csv и key.csv не совпадает")
        if (
            abs(
                _parse_float(window_row.get("duration_s"), f"{wid}: windows.duration_s")
                - duration_s
            )
            > 1e-9
        ):
            raise ValueError(f"{wid}: duration_s в windows.csv и key.csv не совпадает")
        record = str(row.get("record", "")).strip()
        segment = str(row.get("segment", "")).strip()
        if not record or not segment:
            raise ValueError(f"{wid}: пустой record или segment в key.csv")
        parsed_key[wid] = {
            "window_id": wid,
            "patient": str(row.get("patient", "")).strip(),
            "record": record,
            "split": str(row.get("split", "")).strip(),
            "third": _parse_int(row.get("third"), f"{wid}: third"),
            "category": str(row.get("category", "")).strip(),
            "reason": str(row.get("reason", "")).strip(),
            "segment": segment,
            "segment_offset": segment_offset,
            "start": start,
            "stop": stop,
            "local_start": local_start,
            "local_stop": local_stop,
            "fs": fs,
            "duration_s": duration_s,
            "n_samples": n_samples,
        }

    overlaps: list[dict[str, Any]] = []
    by_record: dict[str, list[dict[str, Any]]] = {}
    by_segment: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in parsed_key.values():
        by_record.setdefault(item["record"], []).append(item)
        by_segment.setdefault((item["record"], item["segment"]), []).append(item)
    for record, items in sorted(by_record.items()):
        ordered = sorted(items, key=lambda item: (item["start"], item["stop"]))
        for prev, nxt in zip(ordered, ordered[1:]):
            if prev["stop"] > nxt["start"]:
                overlaps.append(
                    {
                        "kind": "record",
                        "record": record,
                        "window_id1": prev["window_id"],
                        "window_id2": nxt["window_id"],
                        "start1": prev["start"],
                        "stop1": prev["stop"],
                        "start2": nxt["start"],
                        "stop2": nxt["stop"],
                    }
                )
    for (record, segment), items in sorted(by_segment.items()):
        ordered = sorted(
            items, key=lambda item: (item["local_start"], item["local_stop"])
        )
        for prev, nxt in zip(ordered, ordered[1:]):
            if prev["local_stop"] > nxt["local_start"]:
                overlaps.append(
                    {
                        "kind": "segment",
                        "record": record,
                        "segment": segment,
                        "window_id1": prev["window_id"],
                        "window_id2": nxt["window_id"],
                        "local_start1": prev["local_start"],
                        "local_stop1": prev["local_stop"],
                        "local_start2": nxt["local_start"],
                        "local_stop2": nxt["local_stop"],
                    }
                )
    if overlaps:
        first = overlaps[0]
        raise ValueError(
            "окна пересекаются в одной записи: "
            f"{first['window_id1']} и {first['window_id2']} "
            f"({first['record']})"
        )

    with np.load(required["signals"]) as archive:
        signal_keys = list(archive.files)
        arrays = {name: np.asarray(archive[name]) for name in signal_keys}
    expected_ecg = {f"{wid}_ecg" for wid in window_ids}
    expected_ppg = {f"{wid}_ppg" for wid in window_ids}
    missing_ecg = sorted(expected_ecg - set(signal_keys))
    missing_ppg = sorted(expected_ppg - set(signal_keys))
    if missing_ecg:
        raise ValueError(f"нет ЭКГ для окон: {', '.join(missing_ecg)}")
    if missing_ppg:
        raise ValueError(f"нет PPG для окон: {', '.join(missing_ppg)}")
    extra = sorted(set(signal_keys) - expected_ecg - expected_ppg)
    if extra:
        raise ValueError(f"лишние ключи сигналов: {', '.join(extra)}")

    ecg_stats: dict[str, dict[str, Any]] = {}
    ppg_stats: dict[str, dict[str, Any]] = {}
    for wid in window_ids:
        n_samples = parsed_key[wid]["n_samples"]
        for channel, stats_map in (("ecg", ecg_stats), ("ppg", ppg_stats)):
            key = f"{wid}_{channel}"
            array = arrays[key]
            if array.shape != (n_samples,):
                raise ValueError(
                    f"{key}: форма {array.shape} не совпадает с ({n_samples},)"
                )
            if not np.issubdtype(array.dtype, np.number):
                raise ValueError(f"{key}: тип {array.dtype} не числовой")
            if not np.isfinite(array).all():
                raise ValueError(f"{key}: есть NaN или бесконечность")
            max_abs = float(np.max(np.abs(array)))
            if max_abs > MAX_ABS_SIGNAL:
                raise ValueError(
                    f"{key}: диапазон {max_abs:.3f} превышает "
                    f"{MAX_ABS_SIGNAL} (проверьте единицы)"
                )
            stats_map[wid] = _signal_stats(array)

    fs_distribution = Counter(str(item["fs"]) for item in parsed_key.values())
    distributions = {
        "by_split": dict(
            sorted(Counter(item["split"] for item in parsed_key.values()).items())
        ),
        "by_category": dict(
            sorted(Counter(item["category"] for item in parsed_key.values()).items())
        ),
        "by_split_category": {
            f"{split}/{category}": count
            for (split, category), count in sorted(
                Counter(
                    (item["split"], item["category"]) for item in parsed_key.values()
                ).items()
            )
        },
        "by_split_category_third": {
            f"{split}/{category}/{third}": count
            for (split, category, third), count in sorted(
                Counter(
                    (item["split"], item["category"], item["third"])
                    for item in parsed_key.values()
                ).items()
            )
        },
        "by_patient": dict(
            sorted(Counter(item["patient"] for item in parsed_key.values()).items())
        ),
        "by_record": dict(
            sorted(Counter(item["record"] for item in parsed_key.values()).items())
        ),
        "by_segment": dict(
            sorted(Counter(item["segment"] for item in parsed_key.values()).items())
        ),
    }
    validation = {
        "ok": True,
        "n_windows": len(window_ids),
        "window_ids_unique": True,
        "order_preserved": True,
        "overlaps": [],
        "fs": {
            "distribution": dict(sorted(fs_distribution.items())),
            "all_positive": True,
        },
        "units": {
            "max_abs_allowed": MAX_ABS_SIGNAL,
            "ecg": {
                "min": min(item["min"] for item in ecg_stats.values()),
                "max": max(item["max"] for item in ecg_stats.values()),
                "finite": True,
                "dtype": sorted({item["dtype"] for item in ecg_stats.values()}),
            },
            "ppg": {
                "min": min(item["min"] for item in ppg_stats.values()),
                "max": max(item["max"] for item in ppg_stats.values()),
                "finite": True,
                "dtype": sorted({item["dtype"] for item in ppg_stats.values()}),
            },
        },
        "signals": {
            "ecg": {
                "count": len(ecg_stats),
                "missing": [],
                "shape_mismatch": [],
                "per_window": ecg_stats,
            },
            "ppg": {
                "count": len(ppg_stats),
                "missing": [],
                "shape_mismatch": [],
                "per_window": ppg_stats,
            },
        },
        "distributions": distributions,
        "checks": {
            "unique_window_ids": True,
            "no_overlaps": True,
            "all_ecg_present": True,
            "all_ppg_present": True,
            "shapes_match": True,
            "finite_signals": True,
            "units_in_range": True,
        },
    }
    return {
        "windows_rows": windows_rows,
        "key_rows": key_rows,
        "window_ids": window_ids,
        "parsed_key": parsed_key,
        "arrays": arrays,
        "validation": validation,
    }


def _reviewer_readme(reviewer: str) -> str:
    return (
        f"# Рецензент {reviewer}\n\n"
        "Здесь хранится только ваш независимый файл меток `labels.csv`.\n"
        "Не читайте файлы другого рецензента и не открывайте `private/` до\n"
        "завершения первого прохода. Инструкция — в `../../instruction.md`.\n"
        "Шаблон заголовка — в `labels_template.csv`.\n"
    )


def prepare_blind_copy(
    source_dir: Path | str,
    out_dir: Path | str,
    *,
    run_id: str | None = None,
    expected_windows: int | None = 48,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Создаёт слепую копию набора, ключ и PPG отдельно, манифест и инструкцию."""
    source_dir = Path(source_dir)
    out_dir = Path(out_dir)
    if not source_dir.exists():
        raise ValueError(f"нет исходного каталога {source_dir}")
    if out_dir.resolve() == source_dir.resolve():
        raise ValueError("нельзя писать слепую копию в исходный каталог")
    if source_dir.resolve() in out_dir.resolve().parents:
        raise ValueError("нельзя писать слепую копию внутрь исходного каталога")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(
            f"каталог {out_dir} уже существует и не пуст; выберите новый run_id"
        )
    source = _validate_source(source_dir, expected_windows=expected_windows)
    window_ids: list[str] = source["window_ids"]
    arrays: dict[str, np.ndarray] = source["arrays"]
    validation: dict[str, Any] = source["validation"]

    blind_dir = out_dir / "blind"
    private_dir = out_dir / "private"
    reviewers_dir = out_dir / "reviewers"
    blind_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    for reviewer in ("reviewer1", "reviewer2"):
        reviewer_dir = reviewers_dir / reviewer
        reviewer_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            reviewer_dir / "labels_template.csv",
            [{"window_id": wid} for wid in window_ids],
            SESSION_LABEL_COLUMNS,
        )
        (reviewer_dir / "README.md").write_text(_reviewer_readme(reviewer))

    blind_rows = [
        {
            "window_id": wid,
            "fs": source["windows_rows"][index]["fs"],
            "duration_s": source["windows_rows"][index]["duration_s"],
        }
        for index, wid in enumerate(window_ids)
    ]
    _write_csv(blind_dir / "windows.csv", blind_rows, BLIND_WINDOW_COLUMNS)
    ecg_arrays = {f"{wid}_ecg": arrays[f"{wid}_ecg"] for wid in window_ids}
    np.savez_compressed(blind_dir / "signals.npz", **ecg_arrays)  # type: ignore[arg-type]
    shutil.copyfile(source_dir / "key.csv", private_dir / "key.csv")
    ppg_arrays = {f"{wid}_ppg": arrays[f"{wid}_ppg"] for wid in window_ids}
    np.savez_compressed(private_dir / "ppg.npz", **ppg_arrays)  # type: ignore[arg-type]
    _write_json(private_dir / "validation.json", validation)
    (out_dir / "instruction.md").write_text(INSTRUCTION_TEXT)

    summary_path = source_dir / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            loaded = json.loads(summary_path.read_text())
            if isinstance(loaded, dict):
                summary = loaded
        except json.JSONDecodeError:
            summary = {}
    input_paths = [
        source_dir / "windows.csv",
        source_dir / "key.csv",
        source_dir / "signals.npz",
        source_dir / "summary.json",
        source_dir / "labels_template.csv",
        source_dir / "labels_reviewer2_template.csv",
        source_dir / "evaluation.json",
    ]
    input_checksums = {
        rel_path(path): sha256_file(path) for path in input_paths if path.exists()
    }
    output_checksums: dict[str, str] = {}
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            output_checksums[rel_path(path)] = sha256_file(path)
    run_id = run_id or out_dir.name
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "stage": "prepare_blind_review",
        "status": "ok",
        "created_at": datetime.now(UTC).isoformat(),
        "source": rel_path(source_dir),
        "seed": summary.get("seed"),
        "params": {
            "seed": summary.get("seed"),
            "per_stratum": summary.get("per_stratum"),
            "strata": summary.get("strata"),
            "selection_rule": summary.get("selection_rule"),
            "n_windows": len(window_ids),
            "expected_windows": expected_windows,
        },
        "versions": collect_versions(),
        "git_head": git_head(ROOT),
        "commands": [list(command)] if command else [],
        "input_checksums": input_checksums,
        "output_checksums": output_checksums,
        "paths": {
            "blind_windows": rel_path(blind_dir / "windows.csv"),
            "blind_signals": rel_path(blind_dir / "signals.npz"),
            "private_key": rel_path(private_dir / "key.csv"),
            "private_ppg": rel_path(private_dir / "ppg.npz"),
            "validation": rel_path(private_dir / "validation.json"),
            "instruction": rel_path(out_dir / "instruction.md"),
            "reviewer1": rel_path(reviewers_dir / "reviewer1"),
            "reviewer2": rel_path(reviewers_dir / "reviewer2"),
            "manifest": rel_path(out_dir / "manifest.json"),
        },
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def _write_demo_source(
    source_dir: Path,
    *,
    n_windows: int,
    fs: int,
    duration_s: float,
    seed: int,
) -> dict[str, list[int]]:
    """Создаёт синтетический исходный набор с известными R-пиками."""
    if n_windows < 1:
        raise ValueError("число демонстрационных окон должно быть >= 1")
    if fs <= 0:
        raise ValueError("fs должно быть > 0")
    seconds = int(round(duration_s))
    if seconds <= 0:
        raise ValueError("duration_s должно быть > 0")
    duration = float(seconds)
    n_samples = fs * seconds
    rates = (60.0, 75.0, 90.0, 100.0, 70.0, 80.0)
    windows_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    peaks_by_window: dict[str, list[int]] = {}
    t = np.arange(n_samples, dtype=float) / fs
    for index in range(n_windows):
        window_id = f"W{index + 1:04d}"
        bpm = rates[index % len(rates)]
        ecg, truth = make_regular_ecg(
            fs,
            seconds,
            bpm,
            seed=seed + index,
            amplitude=1.0 + 0.05 * (index % 3),
            polarity=1.0 if index % 4 != 3 else -1.0,
        )
        ecg_1d = np.asarray(ecg, dtype=float)[:, 0]
        ppg = 0.5 * np.sin(2.0 * np.pi * (bpm / 60.0) * t - 0.5) + 0.1
        record = f"demo_{index + 1:04d}"
        windows_rows.append(
            {
                "window_id": window_id,
                "split": "demo",
                "fs": fs,
                "duration_s": duration,
                "channels": "ecg+ppg",
                "category": "synthetic",
                "reason": "synthetic",
            }
        )
        key_rows.append(
            {
                "window_id": window_id,
                "patient": "synthetic",
                "record": record,
                "split": "demo",
                "third": 0,
                "category": "synthetic",
                "reason": "synthetic",
                "segment": record,
                "segment_offset": 0,
                "start": 0,
                "stop": n_samples,
                "local_start": 0,
                "local_stop": n_samples,
                "fs": fs,
                "duration_s": duration,
            }
        )
        arrays[f"{window_id}_ecg"] = ecg_1d
        arrays[f"{window_id}_ppg"] = ppg
        peaks_by_window[window_id] = [int(p) for p in truth]
    _write_csv(
        source_dir / "windows.csv",
        windows_rows,
        [
            "window_id",
            "split",
            "fs",
            "duration_s",
            "channels",
            "category",
            "reason",
        ],
    )
    _write_csv(source_dir / "key.csv", key_rows, KEY_COLUMNS)
    np.savez_compressed(source_dir / "signals.npz", **arrays)  # type: ignore[arg-type]
    _write_json(
        source_dir / "summary.json",
        {
            "seed": seed,
            "per_stratum": n_windows,
            "strata": ["synthetic"],
            "selection_rule": "synthetic demo windows with known peaks",
        },
    )
    return peaks_by_window


def prepare_demo_copy(
    out_dir: Path | str,
    *,
    n_windows: int = 5,
    fs: int = 100,
    duration_s: float = 10.0,
    seed: int = 20261221,
    run_id: str | None = None,
    command: Sequence[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Создаёт отдельный синтетический демонстрационный run-каталог.

    Структура совпадает со слепой копией: ``blind/``, ``private/``,
    ``reviewers/reviewer1|2``, ``instruction.md`` и ``manifest.json``.
    Известные пики сохраняются только в ``manifest.json`` (``params.demo_peaks``)
    и не попадают в ``blind/``. Рабочий набор рецензентов не затрагивается.
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force:
            raise ValueError(
                f"каталог {out_dir} уже существует и не пуст; укажите новый "
                "каталог или --force для пересоздания демонстрационного набора"
            )
        manifest_path = out_dir / "manifest.json"
        loaded: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text())
                if isinstance(raw, dict):
                    loaded = raw
            except json.JSONDecodeError:
                loaded = {}
        stage = str(loaded.get("stage", ""))
        is_demo = stage == "prepare_demo_review" or bool(loaded.get("synthetic"))
        if not is_demo:
            raise ValueError(
                f"отказ перезаписывать не-демонстрационный каталог {out_dir}"
            )
        shutil.rmtree(out_dir)
    with tempfile.TemporaryDirectory(prefix="vkr-demo-source-") as tmp:
        source_dir = Path(tmp) / "source"
        source_dir.mkdir(parents=True)
        peaks_by_window = _write_demo_source(
            source_dir,
            n_windows=n_windows,
            fs=fs,
            duration_s=duration_s,
            seed=seed,
        )
        manifest = prepare_blind_copy(
            source_dir,
            out_dir,
            run_id=run_id or out_dir.name,
            expected_windows=n_windows,
            command=command,
        )
    manifest["stage"] = "prepare_demo_review"
    manifest["synthetic"] = True
    manifest["source"] = "synthetic:demo"
    input_checksums = manifest.get("input_checksums")
    if isinstance(input_checksums, dict):
        manifest["input_checksums"] = {
            f"synthetic:{Path(str(key)).name}": value
            for key, value in input_checksums.items()
        }
    params = manifest.setdefault("params", {})
    if isinstance(params, dict):
        params["demo_peaks"] = peaks_by_window
        params["synthetic"] = True
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def _contains_forbidden(text: str) -> list[str]:
    lowered = text.lower()
    return [token for token in FORBIDDEN_BLIND_TOKENS if token in lowered]


def _resolve_manifest_output_path(
    run_dir: Path, rel: str, manifest: Mapping[str, Any] | None
) -> Path | None:
    """Разрешает путь из output_checksums внутри run_dir.

    Поддерживает ключи относительно run_dir и относительно корня code
    (старый формат prepare_blind_copy). Абсолютные пути и выход через ``..``
    за пределы run_dir отклоняются.
    """
    if not rel or Path(rel).is_absolute():
        return None
    run_resolved = run_dir.resolve()
    rel_path_obj = Path(rel)
    prefix: str | None = None
    if isinstance(manifest, Mapping):
        paths = manifest.get("paths")
        if isinstance(paths, Mapping):
            manifest_rel = paths.get("manifest")
            if isinstance(manifest_rel, str) and manifest_rel.endswith("manifest.json"):
                prefix = manifest_rel[: -len("manifest.json")].rstrip("/\\")
    candidates: list[Path] = []
    if prefix:
        normalized = rel.replace("\\", "/")
        prefix_norm = prefix.replace("\\", "/")
        if normalized == prefix_norm or normalized.startswith(prefix_norm + "/"):
            stripped = normalized[len(prefix_norm) :].lstrip("/")
            if stripped:
                candidates.append(run_dir / stripped)
    candidates.append(run_dir / rel_path_obj)
    root_candidate = (ROOT / rel_path_obj).resolve()
    if root_candidate.is_relative_to(run_resolved):
        candidates.append(root_candidate)
    for candidate in candidates:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(run_resolved):
            continue
        if resolved.exists():
            return resolved
    return None


def validate_blind(
    run_dir: Path | str,
    *,
    source_dir: Path | str | None = None,
    expected_windows: int | None = 48,
) -> dict[str, Any]:
    """Проверяет, что в blind/ нет подсказок, PPG и чужих меток."""
    run_dir = Path(run_dir)
    errors: list[str] = []
    checks: dict[str, bool] = {}

    def check(name: str, ok: bool, message: str) -> None:
        checks[name] = ok
        if not ok:
            errors.append(message)

    check("run_dir_exists", run_dir.exists(), f"нет каталога {run_dir}")
    blind_dir = run_dir / "blind"
    private_dir = run_dir / "private"
    check("blind_dir_exists", blind_dir.is_dir(), f"нет каталога {blind_dir}")
    check("private_dir_exists", private_dir.is_dir(), f"нет каталога {private_dir}")
    if not blind_dir.is_dir():
        return {"ok": False, "errors": errors, "checks": checks, "n_windows": 0}

    manifest_path = run_dir / "manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            loaded_manifest = json.loads(manifest_path.read_text())
            if isinstance(loaded_manifest, dict):
                manifest = loaded_manifest
        except json.JSONDecodeError:
            manifest = None
    effective_source: Path | None = Path(source_dir) if source_dir is not None else None
    if effective_source is None and manifest is not None:
        source_value = manifest.get("source")
        if isinstance(source_value, str) and source_value.strip():
            candidate = Path(source_value)
            if not candidate.is_absolute():
                candidate = ROOT / candidate
            if candidate.exists():
                effective_source = candidate

    blind_files = sorted(path.name for path in blind_dir.iterdir() if path.is_file())
    blind_dirs = sorted(path.name for path in blind_dir.iterdir() if path.is_dir())
    allowed_files = {"windows.csv", "signals.npz"}
    check(
        "blind_only_allowed_files",
        set(blind_files) == allowed_files and not blind_dirs,
        "в blind/ должны быть только windows.csv и signals.npz; найдено: "
        f"{blind_files + blind_dirs}",
    )
    check(
        "no_key_in_blind",
        not (blind_dir / "key.csv").exists(),
        "key.csv не должен лежать в blind/",
    )
    check(
        "no_ppg_in_blind",
        not any("ppg" in name.lower() for name in blind_files + blind_dirs),
        "PPG не должен лежать в blind/",
    )
    check(
        "no_labels_in_blind",
        not any(
            "label" in name.lower() or "review" in name.lower()
            for name in blind_files + blind_dirs
        ),
        "метки рецензентов не должны лежать в blind/",
    )

    windows_path = blind_dir / "windows.csv"
    rows: list[dict[str, str]] = []
    header: list[str] = []
    if windows_path.exists():
        with windows_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            header = list(reader.fieldnames or [])
            rows = list(reader)
    check(
        "blind_windows_header",
        header == BLIND_WINDOW_COLUMNS,
        f"заголовок blind/windows.csv должен быть {BLIND_WINDOW_COLUMNS}, "
        f"найдено {header}",
    )
    forbidden_header = [
        name for name in header if name.lower() not in BLIND_WINDOW_COLUMNS
    ]
    check(
        "no_forbidden_fields",
        not forbidden_header,
        f"в blind/windows.csv запрещённые поля: {forbidden_header}",
    )
    if windows_path.exists():
        text_tokens = _contains_forbidden(windows_path.read_text())
        check(
            "no_forbidden_tokens_in_windows",
            not text_tokens,
            f"в blind/windows.csv найдены запрещённые подстроки: {text_tokens}",
        )
    else:
        check("no_forbidden_tokens_in_windows", False, "нет blind/windows.csv")

    ids = [str(row.get("window_id", "")).strip() for row in rows]
    check(
        "window_count",
        expected_windows is None or len(rows) == expected_windows,
        f"ожидалось {expected_windows} окон, найдено {len(rows)}",
    )
    check(
        "unique_window_ids",
        len(set(ids)) == len(ids) and all(ids),
        "window_id в blind/windows.csv пустые или повторяются",
    )
    expected_ids = [f"W{i:04d}" for i in range(1, len(ids) + 1)]
    check(
        "sequential_window_ids",
        ids == expected_ids,
        "window_id должны идти подряд W0001.. в исходном порядке",
    )
    fs_by_id: dict[str, int] = {}
    duration_by_id: dict[str, float] = {}
    for row in rows:
        wid = str(row.get("window_id", "")).strip()
        try:
            fs = int(str(row.get("fs", "")).strip())
            duration_s = float(str(row.get("duration_s", "")).strip())
        except ValueError:
            errors.append(f"{wid}: fs или duration_s не число")
            checks["numeric_fs_duration"] = False
            continue
        if fs <= 0 or duration_s <= 0:
            errors.append(f"{wid}: fs и duration_s должны быть > 0")
            checks["numeric_fs_duration"] = False
        fs_by_id[wid] = fs
        duration_by_id[wid] = duration_s
    checks.setdefault("numeric_fs_duration", True)

    key_path = private_dir / "key.csv"
    check("private_key_exists", key_path.exists(), "нет private/key.csv")
    key_ids: list[str] = []
    if key_path.exists():
        key_ids = [str(row.get("window_id", "")).strip() for row in _read_csv(key_path)]
        check(
            "key_matches_blind_ids",
            set(key_ids) == set(ids),
            "window_id в private/key.csv не совпадают с blind/windows.csv",
        )
    if effective_source is not None:
        source_windows = effective_source / "windows.csv"
        if source_windows.exists():
            source_rows = _read_csv(source_windows)
            source_ids = [str(row.get("window_id", "")).strip() for row in source_rows]
            check(
                "order_preserved_vs_source",
                ids == source_ids,
                "порядок окон в blind/windows.csv не совпадает с исходным",
            )
            window_mismatches: list[str] = []
            if len(source_rows) != len(rows):
                window_mismatches.append(
                    f"число окон {len(rows)} != {len(source_rows)}"
                )
            for blind_row, source_row in zip(rows, source_rows):
                wid = str(blind_row.get("window_id", "")).strip()
                try:
                    blind_fs = int(str(blind_row.get("fs", "")).strip())
                    blind_duration = float(str(blind_row.get("duration_s", "")).strip())
                    source_fs = int(str(source_row.get("fs", "")).strip())
                    source_duration = float(
                        str(source_row.get("duration_s", "")).strip()
                    )
                except ValueError:
                    window_mismatches.append(f"{wid}: fs или duration_s не число")
                    continue
                if (
                    blind_fs != source_fs
                    or abs(blind_duration - source_duration) > 1e-9
                ):
                    window_mismatches.append(
                        f"{wid}: fs/duration_s {blind_fs}/{blind_duration} != "
                        f"{source_fs}/{source_duration}"
                    )
            check(
                "blind_windows_match_source",
                not window_mismatches,
                f"blind/windows.csv не совпадает с исходным: {window_mismatches}",
            )
        else:
            check(
                "order_preserved_vs_source",
                False,
                f"нет исходного файла {source_windows}",
            )
            check(
                "blind_windows_match_source",
                False,
                f"нет исходного файла {source_windows}",
            )
    else:
        check(
            "order_preserved_vs_key",
            ids == key_ids,
            "порядок окон в blind/windows.csv не совпадает с private/key.csv",
        )

    signals_path = blind_dir / "signals.npz"
    check("blind_signals_exists", signals_path.exists(), "нет blind/signals.npz")
    signal_keys: list[str] = []
    arrays: dict[str, np.ndarray] = {}
    if signals_path.exists():
        with np.load(signals_path) as archive:
            signal_keys = list(archive.files)
            arrays = {name: np.asarray(archive[name]) for name in signal_keys}
        forbidden_signal_keys = [
            name for name in signal_keys if _contains_forbidden(name)
        ]
        check(
            "no_forbidden_signal_keys",
            not forbidden_signal_keys,
            f"в blind/signals.npz запрещённые ключи: {forbidden_signal_keys}",
        )
        check(
            "no_ppg_in_blind_signals",
            not any("ppg" in name.lower() for name in signal_keys),
            "в blind/signals.npz есть PPG",
        )
        expected_ecg = {f"{wid}_ecg" for wid in ids}
        check(
            "blind_signals_only_ecg",
            set(signal_keys) == expected_ecg,
            "в blind/signals.npz должны быть только ЭКГ всех окон",
        )
        shape_errors: list[str] = []
        for wid in ids:
            key = f"{wid}_ecg"
            if key not in arrays:
                continue
            n_samples = int(round(fs_by_id.get(wid, 0) * duration_by_id.get(wid, 0)))
            if arrays[key].shape != (n_samples,):
                shape_errors.append(f"{key}: {arrays[key].shape} != ({n_samples},)")
            if not np.isfinite(arrays[key]).all():
                shape_errors.append(f"{key}: есть NaN или бесконечность")
        check(
            "blind_signals_shapes",
            not shape_errors,
            f"ошибки сигналов blind: {shape_errors}",
        )

    if effective_source is not None:
        source_signals = effective_source / "signals.npz"
        if source_signals.exists() and signals_path.exists():
            with np.load(source_signals) as source_archive:
                source_keys = list(source_archive.files)
                source_arrays = {
                    name: np.asarray(source_archive[name]) for name in source_keys
                }
            expected_keys = [f"{wid}_ecg" for wid in ids]
            source_ecg_keys = [name for name in source_keys if name.endswith("_ecg")]
            check(
                "blind_signals_keys_match_source",
                signal_keys == expected_keys and source_ecg_keys == expected_keys,
                "ключи или порядок blind/signals.npz не совпадают с исходным",
            )
            mismatched = [
                name
                for name in expected_keys
                if name not in arrays
                or name not in source_arrays
                or not np.array_equal(arrays[name], source_arrays[name])
            ]
            check(
                "blind_signals_match_source",
                not mismatched,
                f"ЭКГ в blind/signals.npz не совпадает с исходным: {mismatched}",
            )
        else:
            check(
                "blind_signals_match_source",
                False,
                f"нет исходного файла {source_signals}",
            )

    ppg_path = private_dir / "ppg.npz"
    check("private_ppg_exists", ppg_path.exists(), "нет private/ppg.npz")
    if ppg_path.exists():
        with np.load(ppg_path) as archive:
            ppg_keys = set(archive.files)
        check(
            "private_ppg_only_ppg",
            ppg_keys == {f"{wid}_ppg" for wid in ids},
            "private/ppg.npz должен содержать PPG всех окон",
        )
    validation_path = private_dir / "validation.json"
    check(
        "private_validation_exists",
        validation_path.exists(),
        "нет private/validation.json",
    )
    if validation_path.exists():
        try:
            validation = json.loads(validation_path.read_text())
            check(
                "private_validation_ok",
                bool(validation.get("ok")),
                "private/validation.json: ok != true",
            )
        except json.JSONDecodeError:
            check(
                "private_validation_ok",
                False,
                "private/validation.json не читается",
            )

    for reviewer in ("reviewer1", "reviewer2"):
        reviewer_dir = run_dir / "reviewers" / reviewer
        check(
            f"{reviewer}_dir_exists",
            reviewer_dir.is_dir(),
            f"нет каталога reviewers/{reviewer}",
        )
    check(
        "instruction_exists",
        (run_dir / "instruction.md").exists(),
        "нет instruction.md",
    )
    check("manifest_exists", manifest_path.exists(), "нет manifest.json")
    if manifest_path.exists():
        if manifest is None:
            check("manifest_status_ok", False, "manifest.json не читается")
        else:
            check(
                "manifest_status_ok",
                manifest.get("status") == "ok",
                "manifest.json: status != ok",
            )
            checksum_errors: list[str] = []
            output_checksums = manifest.get("output_checksums", {})
            if not isinstance(output_checksums, Mapping):
                checksum_errors.append("output_checksums должен быть объектом")
                output_checksums = {}
            covered: set[str] = set()
            run_resolved = run_dir.resolve()
            for rel, expected in output_checksums.items():
                path = _resolve_manifest_output_path(run_dir, str(rel), manifest)
                if path is None:
                    checksum_errors.append(f"нет файла или путь вне run_dir: {rel}")
                    continue
                covered.add(path.relative_to(run_resolved).as_posix())
                if sha256_file(path) != expected:
                    checksum_errors.append(f"SHA-256 не совпадает: {rel}")
            required_outputs = {"blind/windows.csv", "blind/signals.npz"}
            missing_checksums = sorted(required_outputs - covered)
            if missing_checksums:
                checksum_errors.append(
                    f"в output_checksums нет файлов: {', '.join(missing_checksums)}"
                )
            check(
                "manifest_output_checksums",
                not checksum_errors,
                f"контрольные суммы manifest.json: {checksum_errors}",
            )
    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
        "n_windows": len(rows),
    }
