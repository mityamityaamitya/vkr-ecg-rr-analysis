#!/usr/bin/env python3
"""Обезличенный набор окон для ручной проверки: build/validate/resolve/evaluate.

Примеры:
    PYTHONPATH=src python scripts/review_set.py build
    PYTHONPATH=src python scripts/review_set.py validate --labels \
        results/v2/20261219-v2/evaluation/review_set/labels_template.csv
    PYTHONPATH=src python scripts/review_set.py resolve
    PYTHONPATH=src python scripts/review_set.py evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.review import (  # noqa: E402
    build_review_set,
    evaluate_review,
    load_key,
    load_labels,
    load_proposals,
    load_signals,
    load_windows,
    resolve_discrepancies,
    write_labels,
)

DEFAULT_REVIEW_DIR = Path("results/v2/20261219-v2/evaluation/review_set")
DEFAULT_WINDOWS_CSV = Path("results/v2/20261219-v2/noise/windows.csv")
DEFAULT_DOCS_SUMMARY = Path("docs/results/v2/20261219-v2/review_set_summary.json")


def _default_labels(review_dir: Path) -> Path:
    for name in ("labels_resolved.csv", "labels_reviewer1.csv", "labels_template.csv"):
        path = review_dir / name
        if path.exists():
            return path
    return review_dir / "labels_template.csv"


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
    labels_path = Path(args.labels) if args.labels else _default_labels(review_dir)
    windows = load_windows(review_dir / "windows.csv")
    try:
        labels = load_labels(labels_path, windows, allow_empty=True)
        if not labels:
            result = {
                "labels_available": False,
                "status": "нет разметки",
                "labels": str(labels_path),
                "windows": 0,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        labels = load_labels(labels_path, windows, allow_empty=False)
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    result = {
        "labels_available": True,
        "status": "ok",
        "labels": str(labels_path),
        "windows": len(labels),
        "peaks": sum(len(label.peaks) for label in labels.values()),
        "unreadable_windows": sum(1 for label in labels.values() if label.unreadable),
        "actions": {
            action: sum(1 for label in labels.values() if label.action == action)
            for action in sorted({label.action for label in labels.values()})
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_resolve(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    windows = load_windows(review_dir / "windows.csv")
    labels1_path = (
        Path(args.labels1) if args.labels1 else review_dir / "labels_reviewer1.csv"
    )
    labels2_path = (
        Path(args.labels2) if args.labels2 else review_dir / "labels_reviewer2.csv"
    )
    try:
        labels1 = load_labels(labels1_path, windows, allow_empty=False)
        labels2 = load_labels(labels2_path, windows, allow_empty=False)
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {"labels_available": False, "status": "ошибка", "error": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    result = resolve_discrepancies(
        labels1, labels2, peak_tolerance_samples=args.peak_tolerance_samples
    )
    out_dir = Path(args.out_dir) if args.out_dir else review_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_labels(out_dir / "labels_resolved.csv", result["resolved"])
    (out_dir / "discrepancies.json").write_text(
        json.dumps(result["disputed"], ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {
                "labels_available": True,
                "status": "ok",
                "counts": result["counts"],
                "resolved": str(out_dir / "labels_resolved.csv"),
                "discrepancies": str(out_dir / "discrepancies.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    review_dir = Path(args.review_dir)
    labels_path = Path(args.labels) if args.labels else _default_labels(review_dir)
    windows = load_windows(review_dir / "windows.csv")
    out_path = Path(args.out) if args.out else review_dir / "evaluation.json"
    try:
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
    if not labels:
        result = {
            "labels_available": False,
            "status": "нет оценки",
            "labels": str(labels_path),
            "windows": 0,
            "methods": {},
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    try:
        labels = load_labels(labels_path, windows, allow_empty=False)
        proposals = load_proposals(args.proposals) if args.proposals else None
        signals = None
        if proposals is None:
            signals_path = review_dir / "signals.npz"
            if not signals_path.exists():
                raise ValueError(f"нет файла сигналов {signals_path}")
            signals = load_signals(signals_path)
        key_path = review_dir / "key.csv"
        key = load_key(key_path) if key_path.exists() else None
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
            key=key,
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    compact = {
        "labels_available": result["labels_available"],
        "status": result["status"],
        "windows": result["windows"],
        "methods": {
            method: {
                "counts": data["counts"],
                "metrics": data["metrics"],
            }
            for method, data in result["methods"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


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
    resolve.set_defaults(func=_cmd_resolve)

    evaluate = sub.add_parser("evaluate", help="оценить методы по меткам")
    evaluate.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    evaluate.add_argument("--labels", type=Path, default=None)
    evaluate.add_argument("--proposals", type=Path, default=None)
    evaluate.add_argument("--methods", default=None)
    evaluate.add_argument("--tolerance-ms", type=float, default=100.0)
    evaluate.add_argument("--incomplete", action="store_true")
    evaluate.add_argument("--out", type=Path, default=None)
    evaluate.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
