#!/usr/bin/env python3
"""Обезличенный набор окон для ручной проверки: build/validate/resolve/evaluate.

Примеры:
    PYTHONPATH=src python scripts/review_set.py build
    PYTHONPATH=src python scripts/review_set.py validate --labels \
        results/v2/20261219-v2/evaluation/review_set/labels_template.csv
    PYTHONPATH=src python scripts/review_set.py resolve
    PYTHONPATH=src python scripts/review_set.py evaluate
    PYTHONPATH=src python scripts/review_set.py prepare-blind \
        --source results/v2/20261219-v2/evaluation/review_set \
        --out-dir results/next/20261221-manual-review
    PYTHONPATH=src python scripts/review_set.py validate-blind \
        --run-dir results/next/20261221-manual-review
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.review import (  # noqa: E402
    build_review_set,
    evaluate_review,
    label_coverage,
    load_labels,
    load_proposals,
    load_signals,
    load_windows,
)
from vkr.review_prepare import (  # noqa: E402
    prepare_blind_copy,
    prepare_demo_copy,
    rel_path,
    validate_blind,
)
from vkr.review_session import (  # noqa: E402
    resolve_reviewers,
    verify_resolution_set,
)

DEFAULT_REVIEW_DIR = Path("results/v2/20261219-v2/evaluation/review_set")
DEFAULT_WINDOWS_CSV = Path("results/v2/20261219-v2/noise/windows.csv")
DEFAULT_DOCS_SUMMARY = Path("docs/results/v2/20261219-v2/review_set_summary.json")
DEFAULT_BLIND_RUN_DIR = Path("results/next/20261221-manual-review")
DEFAULT_DEMO_RUN_DIR = Path("results/next/20261221-demo-review")


def _review_paths(review_dir: Path) -> dict[str, Path]:
    """Пути набора: плоский review_set или слепая копия prepare-blind."""
    if (review_dir / "windows.csv").exists():
        return {
            "windows": review_dir / "windows.csv",
            "signals": review_dir / "signals.npz",
            "key": review_dir / "key.csv",
            "labels_resolved": review_dir / "labels_resolved.csv",
            "labels_template": review_dir / "labels_template.csv",
            "labels1": review_dir / "labels_reviewer1.csv",
            "labels2": review_dir / "labels_reviewer2.csv",
            "discrepancies": review_dir / "discrepancies.json",
        }
    if (review_dir / "blind" / "windows.csv").exists():
        return {
            "windows": review_dir / "blind" / "windows.csv",
            "signals": review_dir / "blind" / "signals.npz",
            "key": review_dir / "private" / "key.csv",
            "labels_resolved": review_dir / "labels_resolved.csv",
            "labels_template": (
                review_dir / "reviewers" / "reviewer1" / "labels_template.csv"
            ),
            "labels1": review_dir / "reviewers" / "reviewer1" / "labels.csv",
            "labels2": review_dir / "reviewers" / "reviewer2" / "labels.csv",
            "discrepancies": review_dir / "discrepancies.json",
        }
    raise ValueError(
        f"нет windows.csv в {rel_path(review_dir)} или {rel_path(review_dir / 'blind')}"
    )


def _default_labels(review_dir: Path, paths: dict[str, Path]) -> Path:
    resolved = paths["labels_resolved"]
    if resolved.exists():
        return resolved
    template = paths["labels_template"]
    if template.exists():
        return template
    raise ValueError(
        f"нет labels_resolved.csv в {rel_path(review_dir)}; "
        "согласуйте рецензентов или укажите --labels явно"
    )


def _cmd_build(args: argparse.Namespace) -> int:
    summary = build_review_set(
        args.windows_csv,
        args.review_dir,
        seed=args.seed,
        per_stratum=args.per_stratum,
        tables_dir=args.tables,
        docs_summary=args.docs_summary,
        read_signal=not args.no_signals,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    try:
        paths = _review_paths(review_dir)
        windows = load_windows(paths["windows"])
        labels_path = (
            Path(args.labels) if args.labels else _default_labels(review_dir, paths)
        )
        labels = load_labels(labels_path, windows, allow_empty=True)
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    coverage = label_coverage(labels, windows)
    if not labels:
        result = {
            "labels_available": False,
            "status": "ожидается разметка",
            "labels": rel_path(labels_path),
            "windows": 0,
            "windows_labeled": 0,
            "windows_total": len(windows),
            "missing_windows": coverage["missing_windows"],
            "unfinished_windows": coverage["unfinished_windows"],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    result = {
        "labels_available": True,
        "status": (
            "ok"
            if not coverage["missing_windows"] and not coverage["unfinished_windows"]
            else "частичная разметка"
        ),
        "labels": rel_path(labels_path),
        "windows": len(labels),
        "windows_labeled": len(coverage["finished"]),
        "windows_total": len(windows),
        "missing_windows": coverage["missing_windows"],
        "unfinished_windows": coverage["unfinished_windows"],
        "peaks": sum(len(label.peaks) for label in labels.values()),
        "unreadable_windows": sum(1 for label in labels.values() if label.unreadable),
        "actions": {
            action: sum(1 for label in labels.values() if label.action == action)
            for action in sorted({label.action for label in labels.values()})
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _load_resolutions(path: Path) -> dict[str, dict[str, Any]]:
    """Читает ручные разрешения из JSON: объект по window_id или список."""
    payload = json.loads(path.read_text())
    if isinstance(payload, dict) and isinstance(payload.get("resolutions"), dict):
        payload = payload["resolutions"]
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        for window_id, value in payload.items():
            if not isinstance(value, dict):
                raise ValueError(f"разрешение окна {window_id} должно быть объектом")
            entry = dict(value)
            if (
                "window_id" in entry
                and str(entry["window_id"]).strip() != str(window_id).strip()
            ):
                raise ValueError(
                    f"window_id разрешения {entry['window_id']} != {window_id}"
                )
            entry["window_id"] = str(window_id).strip()
            entries.append(entry)
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            if (
                not isinstance(value, dict)
                or not str(value.get("window_id", "")).strip()
            ):
                raise ValueError(
                    f"элемент {index} разрешений должен содержать window_id"
                )
            entries.append(dict(value))
    else:
        raise ValueError("файл разрешений должен содержать объект или список")
    resolutions: dict[str, dict[str, Any]] = {}
    for entry in entries:
        window_id = str(entry["window_id"]).strip()
        if window_id in resolutions:
            raise ValueError(f"повтор window_id {window_id} в разрешениях")
        resolutions[window_id] = entry
    return resolutions


def _cmd_resolve(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    try:
        paths = _review_paths(review_dir)
        windows = load_windows(paths["windows"])
        labels1_path = Path(args.labels1) if args.labels1 else paths["labels1"]
        labels2_path = Path(args.labels2) if args.labels2 else paths["labels2"]
        resolutions = (
            _load_resolutions(Path(args.resolutions)) if args.resolutions else None
        )
        out_dir = Path(args.out_dir) if args.out_dir else review_dir
        result = resolve_reviewers(
            windows,
            labels1_path,
            labels2_path,
            out_dir,
            peak_tolerance_samples=args.peak_tolerance_samples,
            resolutions=resolutions,
            resolved_by=args.resolved_by,
            note=args.note or "",
            allow_incomplete=True,
            allow_empty_labels=True,
            allow_input_change=args.new_version,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    print(
        json.dumps(
            {
                "labels_available": True,
                "status": result["status"],
                "counts": result["counts"],
                "resolved_windows": sorted(result["resolved"]),
                "disputed_windows": result["disputed_windows"],
                "missing_windows": result["missing_windows"],
                "resolved": rel_path(out_dir / "labels_resolved.csv"),
                "discrepancies": rel_path(out_dir / "discrepancies.json"),
                "history": rel_path(out_dir / "resolution_history.jsonl"),
                "resolution_status": rel_path(out_dir / "resolution_status.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    out_path = Path(args.out) if args.out else review_dir / "evaluation.json"
    if out_path.exists() and not args.force:
        print(
            json.dumps(
                {
                    "labels_available": False,
                    "status": "ошибка",
                    "error": (
                        f"файл {rel_path(out_path)} уже существует; "
                        "укажите --out или --force"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    try:
        paths = _review_paths(review_dir)
        windows = load_windows(paths["windows"])
        labels_path = (
            Path(args.labels) if args.labels else _default_labels(review_dir, paths)
        )
        if args.labels and not labels_path.exists():
            raise ValueError(f"нет файла меток {rel_path(labels_path)}")
        labels = (
            load_labels(labels_path, windows, allow_empty=True)
            if labels_path.exists()
            else {}
        )
        resolved_path = paths["labels_resolved"]
        is_resolved_file = labels_path.resolve() == resolved_path.resolve()
        preliminary = False
        disputed_windows: list[str] = []
        if is_resolved_file:
            check = verify_resolution_set(
                resolved_path=resolved_path,
                discrepancies_path=paths["discrepancies"],
                status_path=review_dir / "resolution_status.json",
                history_path=review_dir / "resolution_history.jsonl",
                labels1_path=paths.get("labels1"),
                labels2_path=paths.get("labels2"),
            )
            disputed_windows = check["disputed_windows"]
        elif labels and not args.preliminary:
            raise ValueError(
                f"файл {rel_path(labels_path)} не является согласованным "
                f"{rel_path(resolved_path)}; для предварительной оценки "
                "укажите --preliminary"
            )
        elif labels:
            preliminary = True
        coverage = label_coverage(labels, windows, disputed_windows=disputed_windows)
        disputed_set = set(disputed_windows)
        missing_windows = [
            w for w in coverage["missing_windows"] if w not in disputed_set
        ]
        unfinished_windows = coverage["unfinished_windows"]
        if is_resolved_file:
            if disputed_windows:
                status = "есть расхождения"
            elif missing_windows or unfinished_windows:
                status = "разметка не завершена"
            elif not labels:
                status = "ожидается разметка"
            else:
                status = None
        else:
            status = "ожидается разметка" if not labels else None
        if status is not None:
            result = {
                "labels_available": False,
                "status": status,
                "labels": rel_path(labels_path),
                "preliminary": preliminary,
                "windows": 0,
                "windows_labeled": len(coverage["finished"]),
                "windows_total": len(windows),
                "missing_windows": missing_windows,
                "unfinished_windows": unfinished_windows,
                "disputed_windows": disputed_windows,
                "methods": {},
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if status == "ожидается разметка" else 1
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    try:
        proposals = load_proposals(args.proposals) if args.proposals else None
        signals = None
        if proposals is None:
            signals_path = paths["signals"]
            if not signals_path.exists():
                raise ValueError(f"нет файла сигналов {rel_path(signals_path)}")
            signals = load_signals(signals_path)
        methods = (
            [m.strip() for m in args.methods.split(",") if m.strip()]
            if args.methods
            else None
        )
        result = evaluate_review(
            labels,
            windows,
            signals,
            proposals=proposals,
            methods=methods,
            tolerance_ms=args.tolerance_ms,
            complete=not args.incomplete,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    if preliminary:
        result["status"] = "предварительная оценка (не согласовано)"
        result["preliminary"] = True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    compact = {
        "labels_available": result["labels_available"],
        "status": result["status"],
        "preliminary": preliminary,
        "windows": result["windows"],
        "windows_labeled": result.get("windows_labeled", result["windows"]),
        "windows_total": result.get("windows_total", len(windows)),
        "missing_windows": result.get("missing_windows", []),
        "unfinished_windows": result.get("unfinished_windows", []),
        "disputed_windows": disputed_windows,
        "methods": {
            method: {
                "has_decisions": data.get("has_decisions"),
                "status": data.get("status"),
                "counts": data["counts"],
                "metrics": data["metrics"],
                "detector": data.get("detector"),
                "filtered": data.get("filtered"),
            }
            for method, data in result["methods"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


def _cmd_prepare_blind(args: argparse.Namespace) -> int:
    command = [
        ".venv/bin/python",
        "scripts/review_set.py",
        "prepare-blind",
        "--source",
        rel_path(args.source),
        "--out-dir",
        rel_path(args.out_dir),
        "--expected-windows",
        str(args.expected_windows),
    ]
    if args.run_id:
        command.extend(["--run-id", args.run_id])
    try:
        manifest = prepare_blind_copy(
            args.source,
            args.out_dir,
            run_id=args.run_id,
            expected_windows=args.expected_windows,
            command=command,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_prepare_demo(args: argparse.Namespace) -> int:
    command = [
        ".venv/bin/python",
        "scripts/review_set.py",
        "prepare-demo",
        "--out-dir",
        rel_path(args.out_dir),
        "--windows",
        str(args.windows),
        "--fs",
        str(args.fs),
        "--duration-s",
        str(args.duration_s),
        "--seed",
        str(args.seed),
    ]
    if args.force:
        command.append("--force")
    try:
        manifest = prepare_demo_copy(
            args.out_dir,
            n_windows=args.windows,
            fs=args.fs,
            duration_s=args.duration_s,
            seed=args.seed,
            run_id=args.run_id,
            command=command,
            force=args.force,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_validate_blind(args: argparse.Namespace) -> int:
    try:
        result = validate_blind(
            args.run_dir,
            source_dir=args.source,
            expected_windows=args.expected_windows,
        )
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"ok": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="создать обезличенный набор и шаблон")
    build.add_argument("--windows-csv", type=Path, default=DEFAULT_WINDOWS_CSV)
    build.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    build.add_argument("--docs-summary", type=Path, default=DEFAULT_DOCS_SUMMARY)
    build.add_argument("--tables", type=Path, default=Path("results/tables"))
    build.add_argument("--seed", type=int, default=20261219)
    build.add_argument("--per-stratum", type=int, default=4)
    build.add_argument("--no-signals", action="store_true")
    build.set_defaults(func=_cmd_build)

    validate = sub.add_parser("validate", help="проверить загруженные метки")
    validate.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    validate.add_argument("--labels", type=Path, default=None)
    validate.set_defaults(func=_cmd_validate)

    resolve = sub.add_parser("resolve", help="согласовать двух рецензентов")
    resolve.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    resolve.add_argument("--labels1", type=Path, default=None)
    resolve.add_argument("--labels2", type=Path, default=None)
    resolve.add_argument("--out-dir", type=Path, default=None)
    resolve.add_argument("--peak-tolerance-samples", type=int, default=2)
    resolve.add_argument(
        "--resolutions",
        type=Path,
        default=None,
        help="JSON с ручными разрешениями по window_id",
    )
    resolve.add_argument("--resolved-by", default=None)
    resolve.add_argument("--note", default="")
    resolve.add_argument(
        "--new-version",
        action="store_true",
        help=(
            "создать новую версию согласования, если входные метки изменились "
            "(прежние файлы архивируются с суффиксом .v<N>)"
        ),
    )
    resolve.set_defaults(func=_cmd_resolve)

    evaluate = sub.add_parser("evaluate", help="оценить методы по меткам")
    evaluate.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    evaluate.add_argument("--labels", type=Path, default=None)
    evaluate.add_argument("--proposals", type=Path, default=None)
    evaluate.add_argument("--methods", default=None)
    evaluate.add_argument("--tolerance-ms", type=float, default=100.0)
    evaluate.add_argument("--incomplete", action="store_true")
    evaluate.add_argument("--out", type=Path, default=None)
    evaluate.add_argument("--force", action="store_true")
    evaluate.add_argument(
        "--preliminary",
        action="store_true",
        help=(
            "разрешить предварительную оценку по файлу, не являющемуся "
            "labels_resolved.csv (результат помечается preliminary)"
        ),
    )
    evaluate.set_defaults(func=_cmd_evaluate)

    prepare_blind = sub.add_parser(
        "prepare-blind", help="создать слепую копию набора для рецензента"
    )
    prepare_blind.add_argument("--source", type=Path, default=DEFAULT_REVIEW_DIR)
    prepare_blind.add_argument("--out-dir", type=Path, default=DEFAULT_BLIND_RUN_DIR)
    prepare_blind.add_argument("--run-id", default=None)
    prepare_blind.add_argument("--expected-windows", type=int, default=48)
    prepare_blind.set_defaults(func=_cmd_prepare_blind)

    prepare_demo = sub.add_parser(
        "prepare-demo",
        help="создать отдельный синтетический демонстрационный набор",
    )
    prepare_demo.add_argument("--out-dir", type=Path, default=DEFAULT_DEMO_RUN_DIR)
    prepare_demo.add_argument("--windows", type=int, default=5)
    prepare_demo.add_argument("--fs", type=int, default=100)
    prepare_demo.add_argument("--duration-s", type=float, default=10.0)
    prepare_demo.add_argument("--seed", type=int, default=20261221)
    prepare_demo.add_argument("--run-id", default=None)
    prepare_demo.add_argument("--force", action="store_true")
    prepare_demo.set_defaults(func=_cmd_prepare_demo)

    validate_blind_parser = sub.add_parser(
        "validate-blind", help="проверить слепоту подготовленного каталога"
    )
    validate_blind_parser.add_argument(
        "--run-dir", type=Path, default=DEFAULT_BLIND_RUN_DIR
    )
    validate_blind_parser.add_argument("--source", type=Path, default=None)
    validate_blind_parser.add_argument("--expected-windows", type=int, default=48)
    validate_blind_parser.set_defaults(func=_cmd_validate_blind)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
