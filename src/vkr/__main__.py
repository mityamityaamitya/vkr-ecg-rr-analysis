import argparse
import json
import logging
from pathlib import Path

from .data import F, T, catalog, repair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "repair", "pilot", "batch"])
    parser.add_argument("--config", type=Path, default=Path("configs/base.json"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--from-dir", type=Path, help="Каталог скачанных .dat для автономного ремонта"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    c = json.loads(args.config.read_text())
    if (
        args.workers < 1
        or len(c["channels"]) != 2
        or len(set(c["channels"])) != 2
        or len(c["bands"]) != 2
        or len(c["hf"]) != 2
        or not c["levels"]
        or c["sources"] < 1
        or c["context_s"] < 1
        or not 0 < c["tolerance_ms"] < 500
        or any(not 0 < x < min(c["rates"]) / 2 for x in c["hf"])
        or any(
            not 0 < c[k] < 1 for k in ("flat", "rail", "high", "drift", "similarity")
        )
        or c["seconds"] < 5
        or any(not 0 < x < 1 for x in c["levels"] + [c["threshold"]])
        or any(not 0 < lo < hi < min(c["rates"]) / 2 for lo, hi in c["bands"])
    ):
        parser.error("Параметры")
    if args.action == "repair":
        repair(args.from_dir)
    if args.action in ("repair", "check"):
        catalog(c["channels"])
    else:
        from .experiment import run

        if args.action == "batch" and (
            not (T / "pilot.json").exists()
            or json.loads((T / "pilot.json").read_text()) != c
        ):
            parser.error("Повторите пилот")
        run(c, args.action == "pilot", args.workers)
        from .report import report

        report(args.action)


if __name__ == "__main__":
    main()
