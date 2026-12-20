import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from . import data
from .config import config_hash, load_config
from .data import catalog, repair
from .manifest import data_volume as collect_data_volume
from .manifest import write_manifest, write_summary_manifest


def _run_id(results_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    name = results_dir.name
    return name if name and name != "results" else "default"


def _stage_dirs(
    results_dir: Path, action: str, rejection_mode: str
) -> tuple[Path, Path]:
    """Каталог таблиц/рисунков и каталог манифеста."""
    if action in ("pilot", "batch"):
        if results_dir == Path("results"):
            return results_dir, results_dir
        if results_dir.name in ("baseline", "candidate"):
            return results_dir, results_dir.parent
        stage = "candidate" if rejection_mode == "v2" else "baseline"
        return results_dir / stage, results_dir
    return results_dir, results_dir


def _count_files(path: Path, pattern: str = "*") -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob(pattern) if p.is_file())


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "repair", "pilot", "batch"])
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--from-dir", type=Path, help="Каталог скачанных .dat для автономного ремонта"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Каталог результатов (по умолчанию results)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Идентификатор запуска (по умолчанию из имени каталога или default)",
    )
    parser.add_argument(
        "--rejection-mode",
        choices=["legacy", "v2"],
        default="legacy",
        help="Режим браковщика: legacy или v2",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.workers < 1:
        parser.error("Число workers должно быть >= 1")
    try:
        c = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run_id = _run_id(args.results_dir, args.run_id)
    stage_dir, manifest_dir = _stage_dirs(
        args.results_dir, args.action, args.rejection_mode
    )
    data.set_paths(stage_dir)
    data.T.mkdir(parents=True, exist_ok=True)
    data.F.mkdir(parents=True, exist_ok=True)
    stage_manifest_path = stage_dir / "manifest.json"
    stage_manifest_path.unlink(missing_ok=True)
    if manifest_dir == stage_dir:
        manifest_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    checks: dict = {"config_valid": True}
    volume: dict = {}
    if args.action == "repair":
        repair(args.from_dir)
    if args.action in ("repair", "check"):
        records, segments = catalog(c["channels"])
        volume = collect_data_volume(
            records=len(records),
            segments=len(segments),
            windows=None,
            results_dir=stage_dir,
        )
        checks.update({"catalog": True, "tables": _count_files(data.T, "*.csv")})
    else:
        if args.action == "batch" and (
            not (data.T / "pilot.json").exists()
            or json.loads((data.T / "pilot.json").read_text()) != c
        ):
            parser.error("Повторите пилот")
        from .experiment import run

        summary = run(
            c,
            args.action == "pilot",
            args.workers,
            rejection_mode=args.rejection_mode,
        )
        from .report import report

        report(args.action)
        volume = collect_data_volume(
            records=summary.get("records"),
            segments=summary.get("segments"),
            windows=summary.get("windows"),
            results_dir=stage_dir,
        )
        checks.update(
            {
                "tables": _count_files(data.T, "*.csv*"),
                "figures": _count_files(data.F, "*.png"),
                "signals": _count_files(data.signals_dir(), "*.npz"),
            }
        )
        if args.action == "batch":
            checks["pilot_config_matches"] = True
    stage = (
        ("candidate" if args.rejection_mode == "v2" else "baseline")
        if args.action in ("pilot", "batch")
        else None
    )
    write_manifest(
        stage_dir,
        run_id=run_id,
        action=args.action,
        mode=args.action,
        rejection_mode=args.rejection_mode,
        config=c,
        config_sha256=config_hash(c),
        checks=checks,
        data_volume=volume,
        started_at=started_at,
        results_path=stage_dir,
        stage=stage,
    )
    if manifest_dir != stage_dir:
        stage_manifest = json.loads(stage_manifest_path.read_text())
        write_summary_manifest(
            manifest_dir,
            run_id=run_id,
            stage=stage or stage_dir.name,
            stage_manifest_path=stage_manifest_path,
            stage_manifest=stage_manifest,
        )


if __name__ == "__main__":
    main()
