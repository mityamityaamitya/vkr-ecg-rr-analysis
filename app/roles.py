"""Роли запуска приложения: автор, рецензент, демонстрация и защита.

Роль и рабочий каталог задаются переменными окружения ``VKR_ROLE``,
``VKR_REVIEWER``, ``VKR_RUN_DIR`` или аргументами после ``--`` при запуске
Streamlit: ``--role``, ``--reviewer``, ``--run-dir``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ROLE_AUTHOR = "author"
ROLE_REVIEWER = "reviewer"
ROLE_DEMO = "demo"
ROLE_PRESENTATION = "presentation"
ROLES = (ROLE_AUTHOR, ROLE_REVIEWER, ROLE_DEMO, ROLE_PRESENTATION)
REVIEWERS = ("reviewer1", "reviewer2")


@dataclass(frozen=True)
class LaunchConfig:
    """Разобранные параметры запуска приложения."""

    role: str
    reviewer: str | None
    run_dir: Path | None
    error: str | None = None
    run_dir_explicit: bool = False


def _parse_args(argv: Sequence[str]) -> dict[str, str]:
    """Достаёт известные флаги из аргументов скрипта, игнорируя чужие."""
    args = list(argv)
    if "--" in args:
        args = args[args.index("--") + 1 :]
    parsed: dict[str, str] = {}
    index = 0
    while index < len(args):
        token = args[index]
        if token in ("--role", "--reviewer", "--run-dir"):
            if index + 1 < len(args):
                key = "run_dir" if token == "--run-dir" else token[2:]
                parsed[key] = args[index + 1]
                index += 2
                continue
        elif token.startswith("--role="):
            parsed["role"] = token.split("=", 1)[1]
        elif token.startswith("--reviewer="):
            parsed["reviewer"] = token.split("=", 1)[1]
        elif token.startswith("--run-dir="):
            parsed["run_dir"] = token.split("=", 1)[1]
        index += 1
    return parsed


def _resolve_path(value: str | None, base: Path) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path


def _demo_manifest_status(run_dir: Path) -> bool | None:
    """Возвращает True/False по manifest.json или None, если манифеста нет."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        payload: Any = json.loads(manifest_path.read_text())
    except OSError, ValueError, json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("stage") == "prepare_demo_review":
        return True
    if payload.get("synthetic") is True:
        return True
    params = payload.get("params")
    if isinstance(params, dict) and params.get("synthetic") is True:
        return True
    return False


def parse_launch_config(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    *,
    code_root: Path | None = None,
    default_run_dir: Path | None = None,
    demo_run_dir: Path | None = None,
) -> LaunchConfig:
    """Разбирает роль, рецензента и рабочий каталог запуска.

    Приоритет: аргументы командной строки, затем переменные окружения,
    затем значения по умолчанию. Если задан рецензент (``VKR_REVIEWER`` или
    ``--reviewer``), но роль явно не указана, выбирается роль ``reviewer``:
    иначе рецензент случайно получил бы авторский доступ к чужим меткам и
    алгоритму. Для рецензента каталог и профиль обязательны; при их
    отсутствии возвращается понятная ошибка без открытия чужих данных.
    """
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    environ = os.environ if env is None else env
    explicit_role = (args.get("role") or environ.get("VKR_ROLE") or "").strip().lower()
    reviewer = (
        args.get("reviewer") or environ.get("VKR_REVIEWER") or ""
    ).strip() or None
    if explicit_role:
        role = explicit_role
    elif reviewer is not None:
        role = ROLE_REVIEWER
    else:
        role = ROLE_AUTHOR
    run_dir_raw = (
        args.get("run_dir") or environ.get("VKR_RUN_DIR") or ""
    ).strip() or None
    run_dir_explicit = run_dir_raw is not None
    base = Path(code_root) if code_root is not None else Path.cwd()
    run_dir = _resolve_path(run_dir_raw, base)

    if role not in ROLES:
        return LaunchConfig(
            role=role,
            reviewer=reviewer,
            run_dir=run_dir,
            error=(
                f"Неизвестная роль запуска {role!r}. Допустимо: {', '.join(ROLES)}."
            ),
            run_dir_explicit=run_dir_explicit,
        )

    if role == ROLE_PRESENTATION:
        return LaunchConfig(
            role=role,
            reviewer=None,
            run_dir=None,
            run_dir_explicit=run_dir_explicit,
        )

    if role == ROLE_REVIEWER:
        if reviewer is None:
            return LaunchConfig(
                role=role,
                reviewer=None,
                run_dir=run_dir,
                error=(
                    "Не указан рецензент: задайте VKR_REVIEWER=reviewer1|reviewer2 "
                    "или --reviewer reviewer1|reviewer2."
                ),
                run_dir_explicit=run_dir_explicit,
            )
        if reviewer not in REVIEWERS:
            return LaunchConfig(
                role=role,
                reviewer=reviewer,
                run_dir=run_dir,
                error=(
                    f"Неизвестный рецензент {reviewer!r}. "
                    f"Допустимо: {', '.join(REVIEWERS)}."
                ),
                run_dir_explicit=run_dir_explicit,
            )
        if run_dir is None:
            return LaunchConfig(
                role=role,
                reviewer=reviewer,
                run_dir=None,
                error=(
                    "Не указан рабочий каталог разметки: задайте VKR_RUN_DIR=... "
                    "или --run-dir ... (только ваша рабочая папка)."
                ),
                run_dir_explicit=run_dir_explicit,
            )
        if not (run_dir / "blind" / "windows.csv").exists():
            return LaunchConfig(
                role=role,
                reviewer=reviewer,
                run_dir=run_dir,
                error=(
                    f"Рабочий каталог {run_dir} не найден или не содержит "
                    "blind/windows.csv. Проверьте VKR_RUN_DIR/--run-dir."
                ),
                run_dir_explicit=run_dir_explicit,
            )
        return LaunchConfig(
            role=role,
            reviewer=reviewer,
            run_dir=run_dir,
            run_dir_explicit=run_dir_explicit,
        )

    if role == ROLE_DEMO:
        if run_dir is None:
            run_dir = demo_run_dir
        if run_dir is None:
            return LaunchConfig(
                role=role,
                reviewer=None,
                run_dir=None,
                error="Не задан демонстрационный каталог.",
                run_dir_explicit=run_dir_explicit,
            )
        if not (run_dir / "blind" / "windows.csv").exists():
            return LaunchConfig(
                role=role,
                reviewer=None,
                run_dir=run_dir,
                error=(
                    f"Демонстрационный набор {run_dir} не найден. Подготовьте его: "
                    f"python scripts/review_set.py prepare-demo --out-dir {run_dir}"
                ),
                run_dir_explicit=run_dir_explicit,
            )
        manifest_demo = _demo_manifest_status(run_dir)
        is_default_working = (
            default_run_dir is not None
            and run_dir.resolve() == Path(default_run_dir).resolve()
        )
        if manifest_demo is False or (manifest_demo is None and is_default_working):
            return LaunchConfig(
                role=role,
                reviewer=None,
                run_dir=run_dir,
                error=(
                    "Демонстрационный режим не может использовать рабочий набор "
                    f"{run_dir}. Укажите отдельный синтетический каталог."
                ),
                run_dir_explicit=run_dir_explicit,
            )
        return LaunchConfig(
            role=role,
            reviewer=None,
            run_dir=run_dir,
            run_dir_explicit=run_dir_explicit,
        )

    if run_dir is None:
        run_dir = default_run_dir
    return LaunchConfig(
        role=role,
        reviewer=None,
        run_dir=run_dir,
        run_dir_explicit=run_dir_explicit,
    )


def list_run_dirs(code_root: Path, current: Path | None = None) -> list[Path]:
    """Список каталогов разметки с blind/windows.csv для выбора автором."""
    base = Path(code_root) / "results" / "next"
    found: list[Path] = []
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child / "blind" / "windows.csv").exists():
                found.append(child)
    if current is not None:
        current = Path(current)
        if current not in found:
            found.append(current)
    return found


def display_run_dir(path: Path, code_root: Path) -> str:
    """Относительный путь от корня code для показа в интерфейсе."""
    try:
        return str(Path(path).resolve().relative_to(Path(code_root).resolve()))
    except ValueError:
        return str(path)
