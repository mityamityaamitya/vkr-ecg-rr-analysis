#!/usr/bin/env python3
"""Потоковый отбор чистых и шумных окон MIMIC по третям записи.

Пример:
    PYTHONPATH=src python scripts/sample_windows.py \
        --config configs/v2.json \
        --out results/v2/20261219-v2/noise/windows.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vkr.sampling import (  # noqa: E402
    load_catalog,
    pilot_timing,
    sample_windows,
    write_summary,
    write_windows_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v2.json")
    parser.add_argument("--out", default="results/v2/20261219-v2/noise/windows.csv")
    parser.add_argument("--summary", default=None)
    parser.add_argument("--pilot-out", default=None)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--tables", default="results/tables")
    args = parser.parse_args()

    c = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary) if args.summary else out.parent / "summary.json"
    pilot_path = (
        Path(args.pilot_out) if args.pilot_out else out.parent / "pilot_timing.json"
    )

    if args.pilot_only:
        timing = pilot_timing(c, tables=Path(args.tables))
        pilot_path.parent.mkdir(parents=True, exist_ok=True)
        pilot_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2))
        print(json.dumps(timing, ensure_ascii=False, indent=2))
        return

    records, segments = load_catalog(Path(args.tables))
    rows, summary_rows, summary = sample_windows(c, records, segments)
    write_windows_csv(rows, out)
    write_summary(summary, summary_rows, summary_path)
    print(
        json.dumps(
            {
                "windows_csv": str(out),
                "summary_json": str(summary_path),
                "selected": len(rows),
                "totals": summary["totals"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
