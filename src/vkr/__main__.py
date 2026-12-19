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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    c = json.loads(args.config.read_text())
    if (
        len(set(c["channels"])) != 2
        or c["seconds"] < 5
        or any(not 0 < x < 1 for x in c["levels"] + [c["threshold"]])
        or any(not 0 < lo < hi < min(c["rates"]) / 2 for lo, hi in c["bands"])
    ):
        parser.error("Параметры")
    if args.action == "repair":
        repair()
    if args.action in ("repair", "check"):
        catalog(c["channels"])
    else:
        from .experiment import run

        if args.action == "batch" and json.loads((T / "pilot.json").read_text()) != c:
            parser.error("Повторите пилот")
        run(c, args.action == "pilot", args.workers)
        from .report import report

        report(args.action)


if __name__ == "__main__":
    main()
