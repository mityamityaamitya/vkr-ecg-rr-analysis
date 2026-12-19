"""Собрать компактные агрегаты для Git без исходных сигналов и разметки."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

from vkr.data import F, T
from vkr.report import aggregate


def main():
    target = Path("docs/results")
    target.mkdir(exist_ok=True)
    if (T / "batch.json").read_bytes() != (T / "pilot.json").read_bytes():
        raise ValueError("Конфигурации пилота и пакетного прогона различаются")
    for mode in ("pilot", "batch"):
        with (T / f"{mode}_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        methods = {r["method"] for r in rows}
        if methods != {"xqrs", "neurokit"}:
            raise ValueError(methods)
        for suffix in ("overall", "curves", "groups"):
            name = f"{mode}_{suffix}.csv"
            shutil.copyfile(T / name, target / name)
        if mode == "batch":
            for method in methods:
                shutil.copyfile(F / f"batch_{method}.png", target / f"{method}.png")
            grouped = aggregate(
                [r for r in rows if r["reference_type"] == "own_clean"],
                ["patient", "method", "cut"],
            )
            records = list(grouped)
            with (target / "patients.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=records[0], lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(records)
    checks = {}
    for mode in ("pilot", "batch"):
        for name in (
            "curves",
            "groups",
            "masks",
            "metrics",
            "nk",
            "overall",
            "peaks",
            "review",
            "rr",
            "summary",
        ):
            path = T / f"{mode}_{name}.csv"
            with path.open("rb") as f:
                checks[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    (target / "checksums.sha256").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(checks.items()))
    )
    shutil.copyfile(target / "checksums.sha256", T.parent / "verified.sha256")
    print(json.loads((T / "batch.json").read_text()))


if __name__ == "__main__":
    main()
