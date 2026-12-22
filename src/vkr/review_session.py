"""Логика сессии ручной разметки ЭКГ без UI-зависимостей.

Хранит координаты пиков и нечитаемых участков в исходных отсчётах, частоту
дискретизации, ID окна, рецензента и версию разметки. Поддерживает черновики,
явное завершение окна, отмену действий, переход между окнами, продолжение
после перезапуска, независимые файлы двух рецензентов и согласование с
историей исправлений.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .review import (
    ACTIONS,
    FINISHED_STATUSES,
    LABEL_VERSION,
    STATUS_COMPLETED,
    STATUS_COMPLETED_NO_PEAKS,
    STATUS_UNFINISHED,
    STATUS_UNREADABLE,
    STATUSES,
    Label,
    _as_label,
    file_lock,
    label_to_row,
    load_labels,
    normalized_status,
    resolve_discrepancies,
    sha256_file,
    write_labels,
    write_text_atomic,
)

__all__ = [
    "LABEL_VERSION",
    "STATUSES",
    "STATUS_UNFINISHED",
    "STATUS_COMPLETED_NO_PEAKS",
    "STATUS_UNREADABLE",
    "STATUS_COMPLETED",
    "FINISHED_STATUSES",
    "WindowState",
    "ReviewSession",
    "SaveConflictError",
    "time_to_sample",
    "sample_to_time",
    "validate_sample",
    "validate_window_state",
    "validate_complete_labels",
    "resolve_reviewers",
    "record_resolution",
    "load_resolution_history",
    "verify_resolution_set",
]


def _check_fs(fs: int) -> int:
    if isinstance(fs, bool) or not isinstance(fs, int) or fs <= 0:
        raise ValueError(
            f"частота дискретизации должна быть положительным целым: {fs!r}"
        )
    return fs


def _check_sample(sample: int, *, name: str = "отсчёт") -> int:
    if isinstance(sample, bool) or not isinstance(sample, int):
        raise ValueError(f"{name} должен быть целым: {sample!r}")
    if sample < 0:
        raise ValueError(f"{name} не может быть отрицательным: {sample}")
    return sample


def time_to_sample(time_s: float, fs: int) -> int:
    """Переводит время в секундах в ближайший отсчёт при частоте fs."""
    _check_fs(fs)
    if isinstance(time_s, bool) or not isinstance(time_s, (int, float)):
        raise ValueError(f"время должно быть числом: {time_s!r}")
    value = float(time_s)
    if not math.isfinite(value):
        raise ValueError("время должно быть конечным")
    if value < 0:
        raise ValueError("время не может быть отрицательным")
    return int(round(value * fs))


def sample_to_time(sample: int, fs: int) -> float:
    """Переводит отсчёт в секунды; обратно к time_to_sample без потерь."""
    _check_fs(fs)
    _check_sample(sample)
    return sample / fs


def validate_sample(sample: int, n_samples: int, *, allow_end: bool = False) -> int:
    """Проверяет целый отсчёт в границах окна [0, n_samples)."""
    _check_sample(sample)
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
        raise ValueError(f"число отсчётов должно быть положительным: {n_samples!r}")
    limit = n_samples if allow_end else n_samples - 1
    if sample > limit:
        raise ValueError(f"отсчёт {sample} вне окна [0, {n_samples})")
    return sample


def _validate_range(start: int, end: int, n_samples: int) -> tuple[int, int]:
    _check_sample(start, name="начало диапазона")
    _check_sample(end, name="конец диапазона")
    if end <= start:
        raise ValueError(f"некорректный нечитаемый участок [{start}, {end})")
    if end > n_samples:
        raise ValueError(
            f"нечитаемый участок [{start}, {end}) вне окна [0, {n_samples})"
        )
    return start, end


def _in_unreadable(sample: int, unreadable: Sequence[tuple[int, int]]) -> bool:
    return any(start <= sample < end for start, end in unreadable)


def _overlaps_unreadable(
    start: int, end: int, unreadable: Sequence[tuple[int, int]]
) -> bool:
    return any(u_start < end and u_end > start for u_start, u_end in unreadable)


def _covers_window(unreadable: Sequence[tuple[int, int]], n_samples: int) -> bool:
    return any(start == 0 and end == n_samples for start, end in unreadable)


def _window_samples(window: Mapping[str, Any]) -> int:
    if "n_samples" in window:
        return int(window["n_samples"])
    return int(round(float(window["duration_s"]) * int(window["fs"])))


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SaveConflictError(Exception):
    """Конфликт при сохранении сессии.

    Поднимается, когда одно и то же окно изменено и на диске (другой сессией),
    и в текущей сессии. Версия на диске сохраняется, изменения сессии не
    записываются. Атрибуты: ``window_id``, ``disk_label``, ``local_label``,
    ``message`` (текст на русском для показа в UI).
    """

    def __init__(
        self,
        window_id: str,
        disk_label: Label | None,
        local_label: Label,
        message: str,
    ) -> None:
        super().__init__(message)
        self.window_id = window_id
        self.disk_label = disk_label
        self.local_label = local_label
        self.message = message


@dataclass
class WindowState:
    """Состояние разметки одного окна в исходных отсчётах."""

    window_id: str
    fs: int
    n_samples: int
    reviewer: str
    peaks: list[int] = field(default_factory=list)
    unreadable: list[tuple[int, int]] = field(default_factory=list)
    status: str = STATUS_UNFINISHED
    corrected: bool = False
    action: str = ""
    notes: str = ""
    label_version: str = LABEL_VERSION

    def snapshot(self) -> dict[str, Any]:
        return {
            "peaks": tuple(self.peaks),
            "unreadable": tuple(self.unreadable),
            "status": self.status,
            "corrected": self.corrected,
            "action": self.action,
            "notes": self.notes,
        }

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        self.peaks = list(snapshot["peaks"])
        self.unreadable = list(snapshot["unreadable"])
        self.status = str(snapshot["status"])
        self.corrected = bool(snapshot["corrected"])
        self.action = str(snapshot["action"])
        self.notes = str(snapshot["notes"])

    def to_label(self) -> Label:
        return Label(
            window_id=self.window_id,
            reviewer=self.reviewer,
            peaks=tuple(self.peaks),
            unreadable=tuple(self.unreadable),
            corrected=self.corrected,
            action=self.action,
            notes=self.notes,
            fs=self.fs,
            label_version=self.label_version,
            status=self.status,
        )


def validate_window_state(state: WindowState) -> list[str]:
    """Проверяет инварианты состояния окна; возвращает список ошибок."""
    errors: list[str] = []
    if state.status not in STATUSES:
        errors.append(f"недопустимый status {state.status!r}")
    if state.fs <= 0:
        errors.append(f"fs должно быть > 0: {state.fs}")
    if state.n_samples <= 0:
        errors.append(f"n_samples должно быть > 0: {state.n_samples}")
    for peak in state.peaks:
        if isinstance(peak, bool) or not isinstance(peak, int):
            errors.append(f"пик должен быть целым: {peak!r}")
        elif peak < 0 or peak >= state.n_samples:
            errors.append(f"пик {peak} вне окна [0, {state.n_samples})")
    if any(b <= a for a, b in zip(state.peaks, state.peaks[1:])):
        errors.append("пики должны быть строго возрастающими без дубликатов")
    for start, end in state.unreadable:
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            errors.append(f"границы участка должны быть целыми: [{start}, {end})")
        elif start < 0 or end <= start or end > state.n_samples:
            errors.append(
                f"некорректный нечитаемый участок [{start}, {end}) "
                f"для окна [0, {state.n_samples})"
            )
    if any(b > c for (_, b), (c, _) in zip(state.unreadable, state.unreadable[1:])):
        errors.append("нечитаемые участки пересекаются или не отсортированы")
    for peak in state.peaks:
        if _in_unreadable(peak, state.unreadable):
            errors.append(f"пик {peak} попадает в нечитаемый участок")
    if state.status == STATUS_COMPLETED and not state.peaks:
        errors.append("status=completed без пиков")
    if state.status == STATUS_COMPLETED_NO_PEAKS and state.peaks:
        errors.append("status=completed_no_peaks с пиками")
    if state.status == STATUS_UNREADABLE:
        if state.peaks:
            errors.append("status=unreadable с пиками")
        if not _covers_window(state.unreadable, state.n_samples):
            errors.append("status=unreadable требует нечитаемый участок на всё окно")
    if state.status in FINISHED_STATUSES and state.action not in ACTIONS:
        errors.append(f"завершённое окно должно иметь action из {ACTIONS}")
    return errors


def _label_content(label: Label | None) -> tuple:
    """Содержимое метки для сравнения версий (без reviewer/fs/версии)."""
    if label is None:
        return ((), (), STATUS_UNFINISHED, False, "", "")
    return (
        label.peaks,
        label.unreadable,
        normalized_status(label),
        label.corrected,
        label.action,
        label.notes,
    )


def _validate_label_state(
    label: Label,
    window_id: str,
    windows: Mapping[str, Mapping[str, Any]],
) -> None:
    """Проверяет метку окна через инварианты WindowState; иначе ValueError."""
    if window_id not in windows:
        raise ValueError(f"неизвестное окно {window_id}")
    window = windows[window_id]
    fs = int(window["fs"])
    n_samples = _window_samples(window)
    if label.fs is not None and label.fs != fs:
        raise ValueError(f"окно {window_id}: fs {label.fs} не совпадает с окном {fs}")
    state = WindowState(
        window_id=window_id,
        fs=fs,
        n_samples=n_samples,
        reviewer=label.reviewer or "resolved",
        peaks=list(label.peaks),
        unreadable=list(label.unreadable),
        status=normalized_status(label),
        corrected=label.corrected,
        action=label.action,
        notes=label.notes,
        label_version=label.label_version or LABEL_VERSION,
    )
    errors = validate_window_state(state)
    if errors:
        raise ValueError(f"окно {window_id}: {'; '.join(errors)}")


class ReviewSession:
    """Сессия разметки одного рецензента."""

    def __init__(
        self,
        windows: Mapping[str, Mapping[str, Any]],
        *,
        reviewer: str,
        labels_path: Path | str,
        label_version: str = LABEL_VERSION,
        load_existing: bool = True,
    ) -> None:
        if not str(reviewer).strip():
            raise ValueError("не указан reviewer")
        if not windows:
            raise ValueError("нет окон для разметки")
        self.reviewer = str(reviewer).strip()
        self.labels_path = Path(labels_path)
        self.label_version = label_version
        self.window_ids = list(windows.keys())
        self._windows: dict[str, WindowState] = {}
        for window_id in self.window_ids:
            window = windows[window_id]
            fs = int(window["fs"])
            n_samples = _window_samples(window)
            if fs <= 0 or n_samples <= 0:
                raise ValueError(f"некорректные параметры окна {window_id}")
            self._windows[window_id] = WindowState(
                window_id=window_id,
                fs=fs,
                n_samples=n_samples,
                reviewer=self.reviewer,
                label_version=self.label_version,
            )
        self._undo: dict[str, list[dict[str, Any]]] = {
            window_id: [] for window_id in self.window_ids
        }
        self._current = 0
        self._base_labels: dict[str, Label] = {}
        self._base_fingerprint: str | None = None
        if load_existing and self.labels_path.exists():
            self._load_existing()

    def _windows_map(self) -> dict[str, dict[str, Any]]:
        return {
            window_id: {
                "fs": state.fs,
                "duration_s": state.n_samples / state.fs,
                "n_samples": state.n_samples,
            }
            for window_id, state in self._windows.items()
        }

    def _load_existing(self) -> None:
        labels = load_labels(self.labels_path, self._windows_map(), allow_empty=True)
        self._base_labels = dict(labels)
        self._base_fingerprint = sha256_file(self.labels_path)
        for window_id, label in labels.items():
            if window_id not in self._windows:
                raise ValueError(
                    f"неизвестный window_id {window_id} в {self.labels_path}"
                )
            if label.reviewer and label.reviewer != self.reviewer:
                raise ValueError(
                    f"файл {self.labels_path} принадлежит рецензенту "
                    f"{label.reviewer}, а не {self.reviewer}"
                )
            if label.label_version and label.label_version != self.label_version:
                raise ValueError(
                    f"версия разметки {label.label_version} не совпадает с "
                    f"{self.label_version}"
                )
            state = self._windows[window_id]
            state.peaks = list(label.peaks)
            state.unreadable = list(label.unreadable)
            state.corrected = label.corrected
            state.notes = label.notes
            state.action = label.action
            state.label_version = label.label_version or self.label_version
            if label.status:
                state.status = label.status
            elif label.action == "unreadable":
                state.status = STATUS_UNREADABLE
            elif label.peaks:
                state.status = STATUS_COMPLETED
            else:
                state.status = STATUS_COMPLETED_NO_PEAKS
            errors = validate_window_state(state)
            if errors:
                raise ValueError(
                    f"окно {window_id} в {self.labels_path}: {'; '.join(errors)}"
                )

    def _state(self, window_id: str) -> WindowState:
        if window_id not in self._windows:
            raise ValueError(f"неизвестное окно {window_id}")
        return self._windows[window_id]

    def _ensure_editable(self, window_id: str) -> WindowState:
        state = self._state(window_id)
        if state.status in FINISHED_STATUSES:
            raise ValueError(
                f"окно {window_id} завершено ({state.status}); изменения запрещены"
            )
        return state

    def _push_undo(self, state: WindowState) -> None:
        self._undo[state.window_id].append(state.snapshot())

    @property
    def current_window_id(self) -> str:
        return self.window_ids[self._current]

    @property
    def current_state(self) -> WindowState:
        return self._windows[self.current_window_id]

    def go_to(self, window_id: str) -> WindowState:
        if window_id not in self._windows:
            raise ValueError(f"неизвестное окно {window_id}")
        self._current = self.window_ids.index(window_id)
        return self._windows[window_id]

    def next_window(self) -> WindowState:
        if self._current >= len(self.window_ids) - 1:
            raise ValueError("это последнее окно")
        self._current += 1
        return self.current_state

    def previous_window(self) -> WindowState:
        if self._current <= 0:
            raise ValueError("это первое окно")
        self._current -= 1
        return self.current_state

    def add_peak(self, window_id: str, sample: int) -> tuple[int, ...]:
        state = self._ensure_editable(window_id)
        validate_sample(sample, state.n_samples)
        if sample in state.peaks:
            raise ValueError(f"дубликат пика {sample} в окне {window_id}")
        if _in_unreadable(sample, state.unreadable):
            raise ValueError(
                f"пик {sample} попадает в нечитаемый участок окна {window_id}"
            )
        self._push_undo(state)
        state.peaks.append(sample)
        state.peaks.sort()
        state.corrected = True
        return tuple(state.peaks)

    def move_peak(
        self, window_id: str, old_sample: int, new_sample: int
    ) -> tuple[int, ...]:
        state = self._ensure_editable(window_id)
        _check_sample(old_sample, name="старый отсчёт")
        if old_sample not in state.peaks:
            raise ValueError(f"пик {old_sample} не найден в окне {window_id}")
        validate_sample(new_sample, state.n_samples)
        if new_sample == old_sample:
            return tuple(state.peaks)
        if new_sample in state.peaks:
            raise ValueError(f"дубликат пика {new_sample} в окне {window_id}")
        if _in_unreadable(new_sample, state.unreadable):
            raise ValueError(
                f"пик {new_sample} попадает в нечитаемый участок окна {window_id}"
            )
        self._push_undo(state)
        state.peaks.remove(old_sample)
        state.peaks.append(new_sample)
        state.peaks.sort()
        state.corrected = True
        return tuple(state.peaks)

    def delete_peak(self, window_id: str, sample: int) -> tuple[int, ...]:
        state = self._ensure_editable(window_id)
        _check_sample(sample, name="отсчёт")
        if sample not in state.peaks:
            raise ValueError(f"пик {sample} не найден в окне {window_id}")
        self._push_undo(state)
        state.peaks.remove(sample)
        state.corrected = True
        return tuple(state.peaks)

    def add_unreadable(
        self, window_id: str, start: int, end: int
    ) -> tuple[tuple[int, int], ...]:
        state = self._ensure_editable(window_id)
        start, end = _validate_range(start, end, state.n_samples)
        if _overlaps_unreadable(start, end, state.unreadable):
            raise ValueError("нечитаемые участки пересекаются")
        inside = [peak for peak in state.peaks if start <= peak < end]
        if inside:
            raise ValueError(
                f"нечитаемый участок [{start}, {end}) содержит пики: {inside}"
            )
        self._push_undo(state)
        state.unreadable.append((start, end))
        state.unreadable.sort()
        state.corrected = True
        return tuple(state.unreadable)

    def update_unreadable(
        self, window_id: str, index: int, start: int, end: int
    ) -> tuple[tuple[int, int], ...]:
        state = self._ensure_editable(window_id)
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"индекс участка должен быть целым: {index!r}")
        if index < 0 or index >= len(state.unreadable):
            raise ValueError(
                f"нет нечитаемого участка с индексом {index} в окне {window_id}"
            )
        start, end = _validate_range(start, end, state.n_samples)
        others = [
            pair for position, pair in enumerate(state.unreadable) if position != index
        ]
        if _overlaps_unreadable(start, end, others):
            raise ValueError("нечитаемые участки пересекаются")
        inside = [peak for peak in state.peaks if start <= peak < end]
        if inside:
            raise ValueError(
                f"нечитаемый участок [{start}, {end}) содержит пики: {inside}"
            )
        self._push_undo(state)
        state.unreadable[index] = (start, end)
        state.unreadable.sort()
        state.corrected = True
        return tuple(state.unreadable)

    def delete_unreadable(
        self, window_id: str, index: int
    ) -> tuple[tuple[int, int], ...]:
        state = self._ensure_editable(window_id)
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"индекс участка должен быть целым: {index!r}")
        if index < 0 or index >= len(state.unreadable):
            raise ValueError(
                f"нет нечитаемого участка с индексом {index} в окне {window_id}"
            )
        self._push_undo(state)
        state.unreadable.pop(index)
        state.corrected = True
        return tuple(state.unreadable)

    def undo(self, window_id: str) -> dict[str, Any]:
        state = self._state(window_id)
        if state.status in FINISHED_STATUSES:
            raise ValueError(
                f"окно {window_id} завершено ({state.status}); отмена запрещена"
            )
        stack = self._undo[window_id]
        if not stack:
            raise ValueError(f"нечего отменять в окне {window_id}")
        state.restore(stack.pop())
        return state.snapshot()

    def finish_window(
        self,
        window_id: str,
        *,
        status: str | None = None,
        notes: str | None = None,
    ) -> Label:
        state = self._state(window_id)
        if state.status in FINISHED_STATUSES:
            raise ValueError(f"окно {window_id} уже завершено ({state.status})")
        if status is None:
            if state.peaks:
                status = STATUS_COMPLETED
            elif _covers_window(state.unreadable, state.n_samples):
                status = STATUS_UNREADABLE
            else:
                status = STATUS_COMPLETED_NO_PEAKS
        if status not in FINISHED_STATUSES:
            raise ValueError(
                f"status должен быть одним из {', '.join(FINISHED_STATUSES)}"
            )
        if status == STATUS_COMPLETED and not state.peaks:
            raise ValueError("нельзя завершить как completed без пиков")
        if status == STATUS_COMPLETED_NO_PEAKS and state.peaks:
            raise ValueError("нельзя завершить как completed_no_peaks с пиками")
        if status == STATUS_UNREADABLE:
            if state.peaks:
                raise ValueError("нельзя завершить как unreadable с пиками")
            if not _covers_window(state.unreadable, state.n_samples):
                raise ValueError(
                    "status=unreadable требует нечитаемый участок на всё окно"
                )
        action = {
            STATUS_COMPLETED: "accept",
            STATUS_COMPLETED_NO_PEAKS: "reject",
            STATUS_UNREADABLE: "unreadable",
        }[status]
        self._push_undo(state)
        state.status = status
        state.action = action
        if notes is not None:
            state.notes = notes
        return state.to_label()

    def mark_unreadable(self, window_id: str, *, notes: str | None = None) -> Label:
        state = self._ensure_editable(window_id)
        self._push_undo(state)
        state.peaks = []
        state.unreadable = [(0, state.n_samples)]
        state.corrected = True
        state.status = STATUS_UNREADABLE
        state.action = "unreadable"
        if notes is not None:
            state.notes = notes
        return state.to_label()

    def labels(self, *, include_unfinished: bool = False) -> dict[str, Label]:
        result: dict[str, Label] = {}
        for window_id in self.window_ids:
            state = self._windows[window_id]
            if not include_unfinished and state.status == STATUS_UNFINISHED:
                continue
            result[window_id] = state.to_label()
        return result

    @staticmethod
    def _label_content(label: Label | None) -> tuple:
        """Содержимое метки для сравнения версий (без reviewer/fs/версии)."""
        return _label_content(label)

    def _apply_disk_label(self, window_id: str, label: Label) -> None:
        """Применяет метку с диска к состоянию окна (после слияния)."""
        state = self._windows[window_id]
        state.peaks = list(label.peaks)
        state.unreadable = list(label.unreadable)
        state.corrected = label.corrected
        state.notes = label.notes
        state.action = label.action
        state.label_version = label.label_version or self.label_version
        if label.status:
            state.status = label.status
        elif label.action == "unreadable":
            state.status = STATUS_UNREADABLE
        elif label.peaks:
            state.status = STATUS_COMPLETED
        else:
            state.status = STATUS_COMPLETED_NO_PEAKS

    def _merge_with_disk(self) -> tuple[dict[str, Label], dict[str, Label]]:
        """Сливает локальные изменения с актуальным файлом на диске.

        Вызывается под блокировкой ``file_lock`` (её удерживает ``save`` на
        весь цикл чтение-слияние-запись). Если файл не менялся с загрузки —
        возвращает локальные метки. Если менялся: для окон, изменённых только
        локально, записывает локальную версию; для окон, изменённых только на
        диске (в том числе завершённых), — версию с диска. Если одно и то же
        окно изменено и там, и там — поднимает SaveConflictError, диск и
        состояние сессии не затрагиваются. Возвращает пару: метки для записи
        и метки с диска, которые нужно применить к состоянию сессии после
        успешной записи.
        """
        non_empty = self.labels_path.exists() and self.labels_path.stat().st_size > 0
        disk_sha = sha256_file(self.labels_path) if non_empty else None
        if disk_sha == self._base_fingerprint:
            return self.labels(include_unfinished=True), {}
        if non_empty:
            disk_labels = load_labels(
                self.labels_path, self._windows_map(), allow_empty=True
            )
        else:
            # Пустой (0 байт) файл на диске трактуем как отсутствие меток.
            disk_labels = {}
        for window_id, label in disk_labels.items():
            if label.reviewer and label.reviewer != self.reviewer:
                raise ValueError(
                    f"файл {self.labels_path} на диске принадлежит "
                    f"рецензенту {label.reviewer}, а не {self.reviewer}"
                )
        merged: dict[str, Label] = {}
        disk_updates: dict[str, Label] = {}
        for window_id in self.window_ids:
            local_label = self._windows[window_id].to_label()
            base_label = self._base_labels.get(window_id)
            disk_label = disk_labels.get(window_id)
            local_changed = self._label_content(local_label) != self._label_content(
                base_label
            )
            disk_changed = self._label_content(disk_label) != self._label_content(
                base_label
            )
            if local_changed and disk_changed:
                raise SaveConflictError(
                    window_id=window_id,
                    disk_label=disk_label,
                    local_label=local_label,
                    message=(
                        f"окно {window_id} изменено и на диске, и в этой "
                        "сессии; версия на диске сохранена, изменения "
                        "сессии не записаны. Закройте другую вкладку "
                        "этого профиля и перезапустите сессию"
                    ),
                )
            if local_changed:
                merged[window_id] = local_label
            elif disk_label is not None:
                merged[window_id] = disk_label
                disk_updates[window_id] = disk_label
            else:
                merged[window_id] = local_label
        return merged, disk_updates

    def save(self) -> Path:
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.labels_path):
            merged, disk_updates = self._merge_with_disk()
            write_labels(self.labels_path, merged, extended=True)
            for window_id, label in disk_updates.items():
                self._apply_disk_label(window_id, label)
            self._base_fingerprint = sha256_file(self.labels_path)
            self._base_labels = {
                window_id: self._windows[window_id].to_label()
                for window_id in self.window_ids
            }
        return self.labels_path

    def save_draft(self, window_id: str | None = None) -> Path:
        if window_id is not None:
            self._state(window_id)
        return self.save()

    def export(self, path: Path | str, *, include_unfinished: bool = False) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_labels(
            target,
            self.labels(include_unfinished=include_unfinished),
            extended=True,
        )
        return target

    def progress(self) -> dict[str, Any]:
        counts = Counter(state.status for state in self._windows.values())
        finished = sum(counts[status] for status in FINISHED_STATUSES)
        return {
            "reviewer": self.reviewer,
            "total": len(self._windows),
            "finished": finished,
            "unfinished": counts.get(STATUS_UNFINISHED, 0),
            "by_status": {status: counts.get(status, 0) for status in STATUSES},
            "current": self.current_window_id,
            "complete": finished == len(self._windows),
        }

    def is_complete(self) -> bool:
        return all(
            state.status in FINISHED_STATUSES for state in self._windows.values()
        )

    def validate(self) -> dict[str, Any]:
        errors: list[str] = []
        per_window: dict[str, list[str]] = {}
        for window_id in self.window_ids:
            window_errors = validate_window_state(self._windows[window_id])
            if window_errors:
                per_window[window_id] = window_errors
                errors.extend(f"{window_id}: {item}" for item in window_errors)
        return {"ok": not errors, "errors": errors, "windows": per_window}


def validate_complete_labels(
    labels: Mapping[str, Label],
    windows: Mapping[str, Mapping[str, Any]],
    *,
    reviewer: str | None = None,
) -> None:
    """Проверяет, что все окна размечены и завершены; иначе ValueError."""
    if not labels:
        raise ValueError("пустой файл разметки")
    errors: list[str] = []
    for window_id in windows:
        if window_id not in labels:
            errors.append(f"нет разметки окна {window_id}")
            continue
        label = labels[window_id]
        if reviewer and label.reviewer and label.reviewer != reviewer:
            errors.append(f"окно {window_id}: reviewer {label.reviewer} != {reviewer}")
        status = normalized_status(label)
        if status == STATUS_UNFINISHED:
            errors.append(f"окно {window_id} не завершено")
        elif status not in FINISHED_STATUSES:
            errors.append(f"окно {window_id}: недопустимый status {status!r}")
        n_samples = _window_samples(windows[window_id])
        for peak in label.peaks:
            if peak < 0 or peak >= n_samples:
                errors.append(f"окно {window_id}: пик {peak} вне окна [0, {n_samples})")
        for start, end in label.unreadable:
            if start < 0 or end <= start or end > n_samples:
                errors.append(
                    f"окно {window_id}: нечитаемый участок [{start}, {end}) "
                    f"вне окна [0, {n_samples})"
                )
        for peak in label.peaks:
            if _in_unreadable(peak, label.unreadable):
                errors.append(
                    f"окно {window_id}: пик {peak} попадает в нечитаемый участок"
                )
        if status == STATUS_COMPLETED and not label.peaks:
            errors.append(f"окно {window_id}: status=completed без пиков")
        if status == STATUS_COMPLETED_NO_PEAKS and label.peaks:
            errors.append(f"окно {window_id}: status=completed_no_peaks с пиками")
        if status == STATUS_UNREADABLE:
            if label.peaks:
                errors.append(f"окно {window_id}: status=unreadable с пиками")
            if not _covers_window(label.unreadable, n_samples):
                errors.append(
                    f"окно {window_id}: status=unreadable требует нечитаемый "
                    "участок на всё окно"
                )
        if status in FINISHED_STATUSES and label.action not in ACTIONS:
            errors.append(
                f"окно {window_id}: завершённое окно должно иметь action из {ACTIONS}"
            )
    if errors:
        raise ValueError("; ".join(errors))


def _coerce_resolution_label(
    value: Label | Mapping[str, Any],
    window_id: str,
    windows: Mapping[str, Mapping[str, Any]],
) -> Label:
    if isinstance(value, Label):
        label = value
    else:
        payload = dict(value)
        payload.setdefault("window_id", window_id)
        label = _as_label(payload)
    if label.window_id != window_id:
        raise ValueError(f"window_id согласования {label.window_id} != {window_id}")
    if window_id not in windows:
        raise ValueError(f"неизвестное окно {window_id}")
    window = windows[window_id]
    fs = int(window["fs"])
    n_samples = _window_samples(window)
    if label.fs is not None and label.fs != fs:
        raise ValueError(f"окно {window_id}: fs {label.fs} не совпадает с окном {fs}")
    peaks = tuple(int(peak) for peak in label.peaks)
    if any(peak < 0 or peak >= n_samples for peak in peaks):
        raise ValueError(f"окно {window_id}: пик вне окна [0, {n_samples})")
    if any(b <= a for a, b in zip(peaks, peaks[1:])):
        raise ValueError(f"окно {window_id}: пики должны быть строго возрастающими")
    unreadable = tuple((int(start), int(end)) for start, end in label.unreadable)
    for start, end in unreadable:
        if start < 0 or end <= start or end > n_samples:
            raise ValueError(
                f"окно {window_id}: нечитаемый участок [{start}, {end}) "
                f"вне окна [0, {n_samples})"
            )
    if any(b > c for (_, b), (c, _) in zip(unreadable, unreadable[1:])):
        raise ValueError(f"окно {window_id}: нечитаемые участки пересекаются")
    for peak in peaks:
        if _in_unreadable(peak, unreadable):
            raise ValueError(
                f"окно {window_id}: пик {peak} попадает в нечитаемый участок"
            )
    status = label.status
    if not status:
        if label.action == "unreadable":
            status = STATUS_UNREADABLE
        elif peaks:
            status = STATUS_COMPLETED
        else:
            status = STATUS_COMPLETED_NO_PEAKS
    if status == STATUS_UNFINISHED:
        raise ValueError(f"окно {window_id}: нельзя согласовать незавершённое окно")
    if status not in FINISHED_STATUSES:
        raise ValueError(f"окно {window_id}: недопустимый status {status!r}")
    if status == STATUS_COMPLETED and not peaks:
        raise ValueError(f"окно {window_id}: status=completed без пиков")
    if status == STATUS_COMPLETED_NO_PEAKS and peaks:
        raise ValueError(f"окно {window_id}: status=completed_no_peaks с пиками")
    if status == STATUS_UNREADABLE:
        if peaks:
            raise ValueError(f"окно {window_id}: status=unreadable с пиками")
        if not _covers_window(unreadable, n_samples):
            raise ValueError(
                f"окно {window_id}: status=unreadable требует участок на всё окно"
            )
    action = label.action
    if not action:
        action = {
            STATUS_COMPLETED: "accept",
            STATUS_COMPLETED_NO_PEAKS: "reject",
            STATUS_UNREADABLE: "unreadable",
        }[status]
    if action not in ACTIONS:
        raise ValueError(
            f"окно {window_id}: action должен быть одним из {', '.join(ACTIONS)}"
        )
    allowed_actions = {
        STATUS_COMPLETED: ("accept", "correct"),
        STATUS_COMPLETED_NO_PEAKS: ("reject",),
        STATUS_UNREADABLE: ("unreadable",),
    }
    if action not in allowed_actions[status]:
        raise ValueError(
            f"окно {window_id}: action {action!r} несовместим со status {status!r}"
        )
    return Label(
        window_id=window_id,
        reviewer="resolved",
        peaks=peaks,
        unreadable=unreadable,
        corrected=label.corrected,
        action=action,
        notes=label.notes,
        fs=fs,
        label_version=label.label_version or LABEL_VERSION,
        status=status,
    )


def _history_entry(
    window_id: str,
    event: str,
    *,
    resolved_by: str,
    note: str = "",
    reasons: Sequence[str] = (),
    label: Mapping[str, Any] | None = None,
    labels1: Mapping[str, Any] | None = None,
    labels2: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "timestamp": _now(),
        "window_id": window_id,
        "event": event,
        "resolved_by": resolved_by,
        "note": note,
        "reasons": list(reasons),
        "label": dict(label) if label is not None else None,
        "labels1": dict(labels1) if labels1 is not None else None,
        "labels2": dict(labels2) if labels2 is not None else None,
    }


def _write_history(path: Path, entries: Sequence[Mapping[str, Any]]) -> None:
    text = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)
    write_text_atomic(path, text)


def _append_history(path: Path, entry: Mapping[str, Any]) -> None:
    existing = load_resolution_history(path)
    existing.append(dict(entry))
    _write_history(path, existing)


def load_resolution_history(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def _resolution_status(
    windows: Mapping[str, Mapping[str, Any]],
    resolved: Mapping[str, Label],
    disputed: Sequence[Mapping[str, Any]],
    *,
    input_sha256: Mapping[str, str] | None = None,
    resolved_sha256: str | None = None,
    version: int = 1,
) -> dict[str, Any]:
    disputed_ids = sorted(str(item["window_id"]) for item in disputed)
    missing = sorted(set(windows) - set(resolved) - set(disputed_ids))
    if disputed_ids:
        status = "есть расхождения"
    elif missing:
        status = "неполное согласование"
    else:
        status = "ok"
    payload: dict[str, Any] = {
        "status": status,
        "resolved_windows": sorted(resolved),
        "disputed_windows": disputed_ids,
        "missing_windows": missing,
        "counts": {
            "total": len(windows),
            "resolved": len(resolved),
            "disputed": len(disputed_ids),
            "missing": len(missing),
        },
        "version": version,
    }
    if input_sha256 is not None:
        payload["input_sha256"] = dict(input_sha256)
    if resolved_sha256 is not None:
        payload["resolved_sha256"] = resolved_sha256
    return payload


def _write_resolution_status(
    out_dir: Path,
    windows: Mapping[str, Mapping[str, Any]],
    resolved: Mapping[str, Label],
    disputed: Sequence[Mapping[str, Any]],
    *,
    input_sha256: Mapping[str, str] | None = None,
    resolved_sha256: str | None = None,
    version: int = 1,
) -> dict[str, Any]:
    payload = _resolution_status(
        windows,
        resolved,
        disputed,
        input_sha256=input_sha256,
        resolved_sha256=resolved_sha256,
        version=version,
    )
    write_text_atomic(
        out_dir / "resolution_status.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return payload


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """Читает JSON-объект; при отсутствии или повреждении возвращает None."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except OSError, json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _versioned_name(name: str, version: int) -> str:
    stem, dot, ext = name.rpartition(".")
    if not dot:
        return f"{name}.v{version}"
    return f"{stem}.v{version}.{ext}"


def _archive_resolution_version(out_dir: Path, current_version: int) -> int:
    """Архивирует файлы текущей версии с суффиксом ``.v<N>``; возвращает новую версию."""
    names = (
        "labels_resolved.csv",
        "discrepancies.json",
        "resolution_history.jsonl",
        "resolution_status.json",
    )
    version = current_version
    while any((out_dir / _versioned_name(name, version)).exists() for name in names):
        version += 1
    for name in names:
        path = out_dir / name
        if path.exists():
            path.rename(out_dir / _versioned_name(name, version))
    return current_version + 1


def resolve_reviewers(
    windows: Mapping[str, Mapping[str, Any]],
    labels1_path: Path | str,
    labels2_path: Path | str,
    out_dir: Path | str,
    *,
    peak_tolerance_samples: int = 2,
    resolutions: Mapping[str, Label | Mapping[str, Any]] | None = None,
    resolved_by: str | None = None,
    note: str = "",
    allow_incomplete: bool = False,
    allow_empty_labels: bool = False,
    allow_input_change: bool = False,
) -> dict[str, Any]:
    """Согласует двух рецензентов после завершения обоих проходов.

    Совпавшие окна фиксируются механически (resolved_by=agreement). Спорные
    окна не разрешаются автоматически: для них нужна явная запись в
    ``resolutions`` с указанием ``resolved_by`` человека. История пишется в
    ``resolution_history.jsonl``. В ``labels_resolved.csv`` все метки имеют
    ``reviewer="resolved"``; исходные метки рецензентов сохраняются в истории.
    ``allow_incomplete`` разрешает неполные файлы (недостающие окна попадают
    в ``missing_windows``), но незавершённые окна по-прежнему запрещены.

    Независимость проходов: ``labels1_path`` и ``labels2_path`` должны быть
    разными файлами, а идентификаторы рецензентов в них — разными (одинаковые
    пики у двух разных рецензентов разрешены).

    Повторный запуск с теми же входами идемпотентен: ручные разрешения и их
    авторы сохраняются, история не обнуляется и не дублируется. Отпечатки
    входных файлов (SHA-256) хранятся в ``resolution_status.json``; если
    входы изменились после согласования, по умолчанию поднимается
    ``ValueError``. С ``allow_input_change=True`` создаётся новая версия:
    прежние файлы архивируются с суффиксом ``.v<N>``, прежняя история
    сохраняется в архиве, согласование начинается заново.
    """
    labels1_path = Path(labels1_path)
    labels2_path = Path(labels2_path)
    if labels1_path.resolve() == labels2_path.resolve():
        raise ValueError(
            "labels1 и labels2 должны быть разными файлами: "
            f"указан один и тот же файл {labels1_path}"
        )
    labels1 = load_labels(labels1_path, windows, allow_empty=allow_empty_labels)
    labels2 = load_labels(labels2_path, windows, allow_empty=allow_empty_labels)
    reviewers1 = {label.reviewer for label in labels1.values() if label.reviewer}
    reviewers2 = {label.reviewer for label in labels2.values() if label.reviewer}
    common_reviewers = sorted(reviewers1 & reviewers2)
    if common_reviewers:
        raise ValueError(
            "идентификаторы рецензентов в labels1 и labels2 должны различаться: "
            f"общие — {', '.join(common_reviewers)}"
        )
    if allow_incomplete:
        for labels in (labels1, labels2):
            for window_id, label in labels.items():
                if normalized_status(label) == STATUS_UNFINISHED:
                    raise ValueError(f"окно {window_id} не завершено")
                _validate_label_state(label, window_id, windows)
    else:
        validate_complete_labels(labels1, windows)
        validate_complete_labels(labels2, windows)
    result = resolve_discrepancies(
        labels1, labels2, peak_tolerance_samples=peak_tolerance_samples
    )
    resolved: dict[str, Label] = dict(result["resolved"])
    disputed: list[dict[str, Any]] = list(result["disputed"])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = out_dir / "labels_resolved.csv"
    discrepancies_path = out_dir / "discrepancies.json"
    history_path = out_dir / "resolution_history.jsonl"
    status_path = out_dir / "resolution_status.json"
    current_input_sha = {
        "labels1": sha256_file(labels1_path),
        "labels2": sha256_file(labels2_path),
    }

    with file_lock(out_dir / "resolution.lock"):
        existing_status = _read_json_object(status_path)
        existing_history = (
            load_resolution_history(history_path) if history_path.exists() else []
        )
        existing_resolved = (
            load_labels(resolved_path, windows, allow_empty=True)
            if resolved_path.exists()
            else {}
        )

        version = 1
        archived = False
        if existing_status is not None:
            stored_sha = existing_status.get("input_sha256")
            if (
                isinstance(stored_sha, dict)
                and stored_sha
                and stored_sha != current_input_sha
            ):
                if not allow_input_change:
                    raise ValueError(
                        "входные метки изменились после согласования: "
                        "повторный запуск требует явной сверки. Запустите с "
                        "allow_input_change=True (CLI: --new-version), чтобы "
                        "создать новую версию с сохранением прежней"
                    )
                version = _archive_resolution_version(
                    out_dir, int(existing_status.get("version", 1))
                )
                archived = True
                existing_history = []
                existing_resolved = {}
            else:
                version = int(existing_status.get("version", 1))

        history: list[dict[str, Any]] = list(existing_history)
        manual_by_window: dict[str, dict[str, Any]] = {}
        for entry in history:
            if entry.get("event") == "manual_resolution" and entry.get("window_id"):
                manual_by_window[str(entry["window_id"])] = entry

        for window_id in sorted(resolved):
            _validate_label_state(resolved[window_id], window_id, windows)
            agreed_label = replace(resolved[window_id], reviewer="resolved")
            resolved[window_id] = agreed_label
            if not any(
                entry.get("event") == "agreed" and entry.get("window_id") == window_id
                for entry in history
            ):
                history.append(
                    _history_entry(
                        window_id,
                        "agreed",
                        resolved_by="agreement",
                        note="метки рецензентов совпали",
                        label=label_to_row(agreed_label),
                        labels1=(
                            label_to_row(labels1[window_id])
                            if window_id in labels1
                            else None
                        ),
                        labels2=(
                            label_to_row(labels2[window_id])
                            if window_id in labels2
                            else None
                        ),
                    )
                )

        if not archived:
            for item in list(disputed):
                window_id = item["window_id"]
                if window_id in manual_by_window and window_id in existing_resolved:
                    label = _coerce_resolution_label(
                        existing_resolved[window_id], window_id, windows
                    )
                    resolved[window_id] = label
                    disputed.remove(item)

        if resolutions:
            disputed_ids = {item["window_id"] for item in disputed}
            unknown: list[str] = []
            for window_id in sorted(resolutions):
                if window_id in disputed_ids:
                    continue
                if window_id in resolved:
                    coerced = _coerce_resolution_label(
                        resolutions[window_id], window_id, windows
                    )
                    if _label_content(coerced) != _label_content(resolved[window_id]):
                        raise ValueError(
                            f"окно {window_id} уже разрешено с другой меткой; "
                            "для изменения согласования создайте новую версию"
                        )
                    continue
                unknown.append(window_id)
            if unknown:
                raise ValueError(f"окна не входят в расхождения: {', '.join(unknown)}")
            for item in list(disputed):
                window_id = item["window_id"]
                if window_id not in resolutions:
                    continue
                value = resolutions[window_id]
                entry_resolved_by = str(resolved_by or "").strip()
                entry_note = note
                if isinstance(value, Mapping):
                    raw_resolved_by = value.get("resolved_by")
                    if raw_resolved_by is not None and str(raw_resolved_by).strip():
                        entry_resolved_by = str(raw_resolved_by).strip()
                    entry_note = str(value.get("note", entry_note))
                if not entry_resolved_by or entry_resolved_by.lower() in (
                    "agreement",
                    "auto",
                ):
                    raise ValueError(
                        "для ручного согласования нужен resolved_by (не agreement/auto)"
                    )
                label = _coerce_resolution_label(value, window_id, windows)
                resolved[window_id] = label
                disputed.remove(item)
                history.append(
                    _history_entry(
                        window_id,
                        "manual_resolution",
                        resolved_by=entry_resolved_by,
                        note=entry_note,
                        reasons=item["reasons"],
                        label=label_to_row(label),
                        labels1=item["labels1"],
                        labels2=item["labels2"],
                    )
                )

        write_labels(resolved_path, resolved, extended=True)
        resolved_sha256 = sha256_file(resolved_path)
        write_text_atomic(
            discrepancies_path,
            json.dumps(disputed, ensure_ascii=False, indent=2) + "\n",
        )
        _write_history(history_path, history)
        status_payload = _write_resolution_status(
            out_dir,
            windows,
            resolved,
            disputed,
            input_sha256=current_input_sha,
            resolved_sha256=resolved_sha256,
            version=version,
        )

    return {
        "status": status_payload["status"],
        "counts": {
            "total": result["counts"]["total"],
            "agreed": result["counts"]["agreed"],
            "disputed": len(disputed),
            "resolved": len(resolved),
            "manual_resolved": len(history) - result["counts"]["agreed"],
        },
        "resolved": resolved,
        "disputed": disputed,
        "disputed_windows": status_payload["disputed_windows"],
        "missing_windows": status_payload["missing_windows"],
        "history": history,
        "version": version,
        "paths": {
            "resolved": str(resolved_path),
            "discrepancies": str(discrepancies_path),
            "history": str(history_path),
            "status": str(status_path),
        },
    }


def record_resolution(
    out_dir: Path | str,
    window_id: str,
    label: Label | Mapping[str, Any],
    *,
    windows: Mapping[str, Mapping[str, Any]],
    resolved_by: str,
    note: str = "",
) -> dict[str, Any]:
    """Добавляет ручное разрешение спорного окна и дописывает историю."""
    if not str(resolved_by).strip() or str(resolved_by).strip().lower() in (
        "agreement",
        "auto",
    ):
        raise ValueError(
            "для ручного согласования нужен resolved_by (не agreement/auto)"
        )
    out_dir = Path(out_dir)
    with file_lock(out_dir / "resolution.lock"):
        discrepancies_path = out_dir / "discrepancies.json"
        if not discrepancies_path.exists():
            raise ValueError(f"нет файла {discrepancies_path}")
        try:
            disputed = json.loads(discrepancies_path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"файл {discrepancies_path} повреждён: {exc}") from exc
        if not isinstance(disputed, list):
            raise ValueError(f"файл {discrepancies_path} должен содержать список")
        item = next(
            (entry for entry in disputed if entry.get("window_id") == window_id),
            None,
        )
        if item is None:
            raise ValueError(f"окно {window_id} не входит в расхождения")
        resolved_path = out_dir / "labels_resolved.csv"
        resolved = (
            load_labels(resolved_path, windows, allow_empty=True)
            if resolved_path.exists()
            else {}
        )
        coerced = _coerce_resolution_label(label, window_id, windows)
        resolved[window_id] = coerced
        write_labels(resolved_path, resolved, extended=True)
        resolved_sha256 = sha256_file(resolved_path)
        remaining = [entry for entry in disputed if entry.get("window_id") != window_id]
        write_text_atomic(
            discrepancies_path,
            json.dumps(remaining, ensure_ascii=False, indent=2) + "\n",
        )
        existing_status = _read_json_object(out_dir / "resolution_status.json") or {}
        input_sha256 = existing_status.get("input_sha256")
        version = int(existing_status.get("version", 1))
        _write_resolution_status(
            out_dir,
            windows,
            resolved,
            remaining,
            input_sha256=input_sha256,
            resolved_sha256=resolved_sha256,
            version=version,
        )
        entry = _history_entry(
            window_id,
            "manual_resolution",
            resolved_by=str(resolved_by).strip(),
            note=note,
            reasons=item.get("reasons", []),
            label=label_to_row(coerced),
            labels1=item.get("labels1"),
            labels2=item.get("labels2"),
        )
        _append_history(out_dir / "resolution_history.jsonl", entry)
    return entry


def _status_string_list(status: Mapping[str, Any], field: str) -> list[str]:
    """Возвращает отсортированный список строк из поля resolution_status.json."""
    value = status.get(field)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(
            f"resolution_status.json: поле {field} должно быть списком строк"
        )
    return sorted(value)


def verify_resolution_set(
    *,
    resolved_path: Path,
    discrepancies_path: Path,
    status_path: Path,
    history_path: Path,
    labels1_path: Path | None = None,
    labels2_path: Path | None = None,
) -> dict[str, Any]:
    """Проверяет комплект согласования перед итоговым расчётом.

    Проверяет наличие и валидность ``labels_resolved.csv``,
    ``discrepancies.json``, ``resolution_status.json`` и
    ``resolution_history.jsonl``, согласованность списков спорных и
    разрешённых окон, статуса, истории ручных разрешений, хеш
    ``labels_resolved.csv`` (``resolved_sha256``) и совпадение входных меток
    (``labels1``/``labels2``) с отпечатками из ``resolution_status.json``.
    Проверка не зависит от имён файлов.

    Возвращает ``{"disputed_windows": [...], "input_sha256": {...}}``.
    Поднимает ``ValueError`` при повреждённых, неполных или устаревших данных.
    """
    if not resolved_path.exists():
        raise ValueError(
            f"нет файла {resolved_path.name}: комплект согласования неполный"
        )
    for name, path in (
        ("discrepancies.json", discrepancies_path),
        ("resolution_status.json", status_path),
        ("resolution_history.jsonl", history_path),
    ):
        if not path.exists():
            raise ValueError(f"нет файла {name}: комплект согласования неполный")
    try:
        payload = json.loads(discrepancies_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"discrepancies.json повреждён: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("discrepancies.json должен содержать список расхождений")
    disputed_from_file = sorted(
        {
            str(item.get("window_id"))
            for item in payload
            if isinstance(item, dict) and item.get("window_id")
        }
    )
    try:
        status = json.loads(status_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"resolution_status.json повреждён: {exc}") from exc
    if not isinstance(status, dict):
        raise ValueError("resolution_status.json должен содержать JSON-объект")
    disputed_from_status = _status_string_list(status, "disputed_windows")
    resolved_from_status = _status_string_list(status, "resolved_windows")
    missing_from_status = _status_string_list(status, "missing_windows")
    if disputed_from_file != disputed_from_status:
        raise ValueError(
            "discrepancies.json и resolution_status.json не согласованы "
            "по списку спорных окон"
        )
    status_value = status.get("status")
    if not isinstance(status_value, str):
        raise ValueError("resolution_status.json: поле status должно быть строкой")
    expected_status = (
        "есть расхождения"
        if disputed_from_status
        else "неполное согласование"
        if missing_from_status
        else "ok"
    )
    if status_value != expected_status:
        raise ValueError(
            f"resolution_status.json: status {status_value!r} не согласован "
            f"со списками окон (ожидается {expected_status!r})"
        )
    expected_resolved_sha = status.get("resolved_sha256")
    if not isinstance(expected_resolved_sha, str) or not expected_resolved_sha:
        raise ValueError("resolution_status.json: нет resolved_sha256")
    if sha256_file(resolved_path) != expected_resolved_sha:
        raise ValueError(
            "labels_resolved.csv изменён после согласования: SHA-256 не "
            "совпадает с resolution_status.json; повторите resolve"
        )
    try:
        resolved_labels = load_labels(resolved_path, allow_empty=True)
    except (OSError, ValueError) as exc:
        raise ValueError(f"labels_resolved.csv повреждён: {exc}") from exc
    if sorted(resolved_labels) != resolved_from_status:
        raise ValueError(
            "labels_resolved.csv и resolution_status.json не согласованы "
            "по списку разрешённых окон"
        )
    try:
        history = load_resolution_history(history_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"resolution_history.jsonl повреждён: {exc}") from exc
    agreed_ids: set[str] = set()
    manual_ids: set[str] = set()
    for entry in history:
        if not isinstance(entry, dict):
            raise ValueError("resolution_history.jsonl: запись должна быть объектом")
        event = entry.get("event")
        window_id = entry.get("window_id")
        if event == "agreed":
            if window_id:
                agreed_ids.add(str(window_id))
        elif event == "manual_resolution":
            if not window_id:
                raise ValueError(
                    "resolution_history.jsonl: manual_resolution без window_id"
                )
            wid = str(window_id)
            manual_ids.add(wid)
            resolved_by = str(entry.get("resolved_by", "")).strip()
            if not resolved_by or resolved_by.lower() in ("agreement", "auto"):
                raise ValueError(
                    f"resolution_history.jsonl: ручное разрешение окна {wid} "
                    "без корректного resolved_by"
                )
    for window_id in resolved_from_status:
        if window_id not in agreed_ids and window_id not in manual_ids:
            raise ValueError(
                f"resolution_history.jsonl: нет записи о разрешении окна {window_id}"
            )
    for window_id in sorted(manual_ids):
        if window_id not in resolved_from_status:
            raise ValueError(
                f"resolution_history.jsonl: ручное разрешение окна {window_id} "
                "отсутствует в labels_resolved.csv"
            )
    input_sha = status.get("input_sha256")
    if not isinstance(input_sha, dict):
        raise ValueError("resolution_status.json: нет input_sha256")
    for key in ("labels1", "labels2"):
        value = input_sha.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"resolution_status.json: нет input_sha256.{key}")
    if input_sha["labels1"] == input_sha["labels2"]:
        raise ValueError(
            "resolution_status.json: input_sha256.labels1 и labels2 совпадают; "
            "входные файлы рецензентов должны быть разными"
        )
    if labels1_path is None or labels2_path is None:
        missing_key = "labels1" if labels1_path is None else "labels2"
        raise ValueError(f"не передан путь входных меток {missing_key}")
    if not labels1_path.exists():
        raise ValueError(f"нет файла входных меток labels1: {labels1_path}")
    if not labels2_path.exists():
        raise ValueError(f"нет файла входных меток labels2: {labels2_path}")
    if labels1_path.resolve() == labels2_path.resolve():
        raise ValueError("labels1 и labels2 должны быть разными файлами")
    for key, labels_path in (("labels1", labels1_path), ("labels2", labels2_path)):
        if sha256_file(labels_path) != input_sha[key]:
            raise ValueError(
                f"labels_resolved.csv устарел: входные метки {key} "
                "изменились после согласования; повторите resolve "
                "(при необходимости с --new-version)"
            )
    return {"disputed_windows": disputed_from_file, "input_sha256": input_sha}
