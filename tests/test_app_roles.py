"""Проверки ролей запуска и выбора рабочего каталога разметки."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from app import roles  # noqa: E402


def _make_run(root: Path, name: str) -> Path:
    run_dir = root / "results" / "next" / name
    (run_dir / "blind").mkdir(parents=True)
    (run_dir / "blind" / "windows.csv").write_text(
        "window_id,fs,duration_s\nW0001,100,10.0\n"
    )
    return run_dir


def test_parse_launch_config_defaults_to_author(tmp_path):
    run_dir = _make_run(tmp_path, "manual")
    config = roles.parse_launch_config(
        argv=[],
        env={},
        code_root=tmp_path,
        default_run_dir=run_dir,
        demo_run_dir=tmp_path / "demo",
    )
    assert config.error is None
    assert config.role == roles.ROLE_AUTHOR
    assert config.reviewer is None
    assert config.run_dir == run_dir


def test_parse_launch_config_env_and_cli_priority(tmp_path):
    run_dir = _make_run(tmp_path, "manual")
    config = roles.parse_launch_config(
        argv=["--role", "reviewer", "--reviewer", "reviewer2"],
        env={
            "VKR_ROLE": "author",
            "VKR_REVIEWER": "reviewer1",
            "VKR_RUN_DIR": str(run_dir),
        },
        code_root=tmp_path,
    )
    assert config.error is None
    assert config.role == roles.ROLE_REVIEWER
    assert config.reviewer == "reviewer2"
    assert config.run_dir == run_dir

    config2 = roles.parse_launch_config(
        argv=["--role=demo", "--run-dir=results/next/manual"],
        env={},
        code_root=tmp_path,
    )
    assert config2.error is None
    assert config2.role == roles.ROLE_DEMO
    assert config2.run_dir == run_dir


def test_parse_launch_config_reviewer_requires_profile_and_run_dir(tmp_path):
    run_dir = _make_run(tmp_path, "manual")
    missing_reviewer = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "reviewer", "VKR_RUN_DIR": str(run_dir)},
        code_root=tmp_path,
    )
    assert missing_reviewer.error is not None
    assert "рецензент" in missing_reviewer.error.lower()

    missing_run = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "reviewer", "VKR_REVIEWER": "reviewer1"},
        code_root=tmp_path,
    )
    assert missing_run.error is not None
    assert "рабочий каталог" in missing_run.error.lower()

    bad_reviewer = roles.parse_launch_config(
        argv=[],
        env={
            "VKR_ROLE": "reviewer",
            "VKR_REVIEWER": "reviewer3",
            "VKR_RUN_DIR": str(run_dir),
        },
        code_root=tmp_path,
    )
    assert bad_reviewer.error is not None
    assert "неизвестный рецензент" in bad_reviewer.error.lower()

    missing_dir = roles.parse_launch_config(
        argv=[],
        env={
            "VKR_ROLE": "reviewer",
            "VKR_REVIEWER": "reviewer1",
            "VKR_RUN_DIR": str(tmp_path / "missing"),
        },
        code_root=tmp_path,
    )
    assert missing_dir.error is not None
    assert "не найден" in missing_dir.error.lower()


def test_parse_launch_config_demo_uses_separate_default(tmp_path):
    demo_dir = _make_run(tmp_path, "demo")
    config = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo"},
        code_root=tmp_path,
        demo_run_dir=demo_dir,
    )
    assert config.error is None
    assert config.role == roles.ROLE_DEMO
    assert config.run_dir == demo_dir

    missing = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo"},
        code_root=tmp_path,
        demo_run_dir=tmp_path / "missing-demo",
    )
    assert missing.error is not None
    assert "prepare-demo" in missing.error

    working = _make_run(tmp_path, "manual")
    forbidden = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo", "VKR_RUN_DIR": str(working)},
        code_root=tmp_path,
        default_run_dir=working,
        demo_run_dir=demo_dir,
    )
    assert forbidden.error is not None
    assert "рабочий набор" in forbidden.error.lower()


def test_reviewer_env_without_role_defaults_to_reviewer(tmp_path):
    run_dir = _make_run(tmp_path, "manual")
    config = roles.parse_launch_config(
        argv=[],
        env={"VKR_REVIEWER": "reviewer1", "VKR_RUN_DIR": str(run_dir)},
        code_root=tmp_path,
        default_run_dir=run_dir,
    )
    assert config.error is None
    assert config.role == roles.ROLE_REVIEWER
    assert config.reviewer == "reviewer1"
    assert config.run_dir == run_dir
    assert config.run_dir_explicit is True

    missing_run = roles.parse_launch_config(
        argv=[],
        env={"VKR_REVIEWER": "reviewer1"},
        code_root=tmp_path,
        default_run_dir=run_dir,
    )
    assert missing_run.role == roles.ROLE_REVIEWER
    assert missing_run.error is not None
    assert "рабочий каталог" in missing_run.error.lower()

    cli_reviewer = roles.parse_launch_config(
        argv=["--reviewer", "reviewer2", "--run-dir", str(run_dir)],
        env={},
        code_root=tmp_path,
        default_run_dir=run_dir,
    )
    assert cli_reviewer.error is None
    assert cli_reviewer.role == roles.ROLE_REVIEWER
    assert cli_reviewer.reviewer == "reviewer2"


def test_demo_role_checks_manifest_stage_not_only_default_path(tmp_path):
    demo_dir = _make_run(tmp_path, "demo")
    (demo_dir / "manifest.json").write_text(
        json.dumps({"stage": "prepare_demo_review", "synthetic": True})
    )
    working_dir = _make_run(tmp_path, "working-copy")
    (working_dir / "manifest.json").write_text(
        json.dumps({"stage": "prepare_blind_review"})
    )

    rejected = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo", "VKR_RUN_DIR": str(working_dir)},
        code_root=tmp_path,
        default_run_dir=demo_dir,
        demo_run_dir=demo_dir,
    )
    assert rejected.error is not None
    assert "рабочий набор" in rejected.error.lower()

    # Манифест с prepare_demo_review разрешает демо-режим даже на пути
    # default_run_dir: проверяется содержимое набора, а не только путь.
    allowed = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo", "VKR_RUN_DIR": str(demo_dir)},
        code_root=tmp_path,
        default_run_dir=demo_dir,
        demo_run_dir=demo_dir,
    )
    assert allowed.error is None
    assert allowed.role == roles.ROLE_DEMO
    assert allowed.run_dir == demo_dir

    synthetic_dir = _make_run(tmp_path, "synthetic-copy")
    (synthetic_dir / "manifest.json").write_text(
        json.dumps({"stage": "prepare_blind_review", "synthetic": True})
    )
    synthetic = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "demo", "VKR_RUN_DIR": str(synthetic_dir)},
        code_root=tmp_path,
        default_run_dir=demo_dir,
        demo_run_dir=demo_dir,
    )
    assert synthetic.error is None
    assert synthetic.role == roles.ROLE_DEMO


def test_parse_launch_config_presentation_does_not_require_run_dir(tmp_path):
    config = roles.parse_launch_config(
        argv=["--role", "presentation"],
        env={},
        code_root=tmp_path,
        default_run_dir=tmp_path / "manual",
        demo_run_dir=tmp_path / "demo",
    )
    assert config.role == roles.ROLE_PRESENTATION
    assert config.error is None
    assert config.run_dir is None
    assert config.reviewer is None


def test_parse_launch_config_presentation_env(tmp_path):
    config = roles.parse_launch_config(
        argv=[],
        env={"VKR_ROLE": "presentation"},
        code_root=tmp_path,
        default_run_dir=tmp_path / "manual",
        demo_run_dir=tmp_path / "demo",
    )
    assert config.role == roles.ROLE_PRESENTATION
    assert config.error is None
    assert config.run_dir is None

    # Явная роль защиты игнорирует рецензента и рабочий каталог.
    with_reviewer = roles.parse_launch_config(
        argv=["--role", "presentation", "--reviewer", "reviewer1"],
        env={"VKR_REVIEWER": "reviewer2", "VKR_RUN_DIR": str(tmp_path / "manual")},
        code_root=tmp_path,
    )
    assert with_reviewer.role == roles.ROLE_PRESENTATION
    assert with_reviewer.error is None
    assert with_reviewer.reviewer is None
    assert with_reviewer.run_dir is None


def test_parse_launch_config_unknown_role_lists_presentation(tmp_path):
    config = roles.parse_launch_config(
        argv=["--role", "unknown"],
        env={},
        code_root=tmp_path,
    )
    assert config.error is not None
    assert "presentation" in config.error


def test_list_run_dirs_finds_blind_runs_and_current(tmp_path):
    run1 = _make_run(tmp_path, "run1")
    run2 = _make_run(tmp_path, "run2")
    (tmp_path / "results" / "next" / "empty").mkdir(parents=True)
    current = tmp_path / "external-run"
    found = roles.list_run_dirs(tmp_path, current=current)
    assert run1 in found
    assert run2 in found
    assert current in found
    assert all(path.name != "empty" for path in found)
    assert roles.display_run_dir(run1, tmp_path) == "results/next/run1"
    assert roles.display_run_dir(current, tmp_path) == "external-run"
