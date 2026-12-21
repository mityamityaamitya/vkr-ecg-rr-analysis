import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from . import data
from .config import config_hash, load_config
from .data import catalog, repair
from .detection import METHODS
from .manifest import data_volume as collect_data_volume
from .manifest import write_manifest, write_summary_manifest
from .rejection import (
    DEFAULT_REJECTION_MODE,
    mode_ppg_mode,
    mode_threshold,
    mode_version,
    resolve_rejection_mode,
)


def _run_id(results_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    name = results_dir.name
    return name if name and name != "results" else "default"


def _stage_dirs(
    results_dir: Path, action: str, rejection_mode: str
) -> tuple[Path, Path]:
    """Каталог таблиц/рисунков и каталог манифеста."""
    canonical = resolve_rejection_mode(rejection_mode)
    if action in ("pilot", "batch"):
        if results_dir == Path("results"):
            return results_dir, results_dir
        if results_dir.name in ("baseline", "candidate"):
            return results_dir, results_dir.parent
        stage = "candidate" if canonical.startswith("v2") else "baseline"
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
        default=None,
        help="Каталог результатов (по умолчанию results/next/<run-id>)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Идентификатор запуска (по умолчанию из имени каталога)",
    )
    parser.add_argument(
        "--rejection-mode",
        choices=[
            "no_rejection",
            "legacy",
            "v2_ecg",
            "v2_ppg",
            "v2_auto",
            "v2",
        ],
        default=None,
        help=(
            "Режим браковщика: no_rejection, legacy, v2_ecg (по умолчанию), "
            "v2_ppg, v2_auto (алиас v2)"
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.workers < 1:
        parser.error("Число workers должно быть >= 1")
    try:
        c = load_config(args.config)
        requested = args.rejection_mode or c.get(
            "rejection_mode", DEFAULT_REJECTION_MODE
        )
        canonical_mode = resolve_rejection_mode(requested)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.run_id is not None and (
        not args.run_id
        or Path(args.run_id).name != args.run_id
        or args.run_id in (".", "..")
    ):
        parser.error("Укажите простое имя прогона без пути")
    if args.results_dir is None:
        args.results_dir = Path("results/next") / (
            args.run_id or f"cli-{canonical_mode}"
        )
    run_id = _run_id(args.results_dir, args.run_id)
    stage_dir, manifest_dir = _stage_dirs(args.results_dir, args.action, canonical_mode)
    stage_manifest_path = stage_dir / "manifest.json"
    if stage_dir.resolve() == Path(
        "results"
    ).resolve() or stage_dir.resolve().is_relative_to(
        Path("results/v2/20261219-v2").resolve()
    ):
        parser.error("Выберите отдельный каталог для нового прогона")
    summary_path = manifest_dir / "manifest.json"
    if manifest_dir != stage_dir and summary_path.exists():
        existing = json.loads(summary_path.read_text())
        if "input_checksums" in existing or existing.get("run_id") != run_id:
            parser.error(
                "Каталог занят другим экспериментом. Укажите новый --results-dir"
            )
    if stage_manifest_path.exists():
        previous = json.loads(stage_manifest_path.read_text())
        if previous.get("stages") or previous.get("run_id") != run_id:
            parser.error("В каталоге другой прогон. Укажите новый --results-dir")
        if args.action in ("pilot", "batch") and (
            previous.get("rejection_mode") != canonical_mode
            or previous.get("config_sha256") != config_hash(c)
        ):
            parser.error(
                "В каталоге другой режим или конфигурация. Укажите новый --results-dir"
            )
    elif args.action == "batch":
        parser.error("Повторите пилот для этого режима")
    if args.action == "batch":
        pilot = stage_dir / "tables/pilot.json"
        if not pilot.exists() or json.loads(pilot.read_text()) != c:
            parser.error("Повторите пилот")
    data.set_paths(stage_dir)
    data.T.mkdir(parents=True, exist_ok=True)
    data.F.mkdir(parents=True, exist_ok=True)
    if manifest_dir == stage_dir:
        manifest_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    checks: dict = {"config_valid": True}
    volume: dict = {}
    summary: dict = {}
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
        from .experiment import run

        summary = run(
            c,
            args.action == "pilot",
            args.workers,
            rejection_mode=canonical_mode,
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
        ("candidate" if canonical_mode.startswith("v2") else "baseline")
        if args.action in ("pilot", "batch")
        else None
    )
    write_manifest(
        stage_dir,
        run_id=run_id,
        action=args.action,
        mode=args.action,
        rejection_mode=canonical_mode,
        requested_rejection_mode=requested,
        threshold=mode_threshold(c, canonical_mode),
        ppg_mode=mode_ppg_mode(canonical_mode),
        detectors=list(METHODS),
        version=mode_version(canonical_mode),
        counters=summary.get("counters") if summary else None,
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
