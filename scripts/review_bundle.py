"""Собрать компактные агрегаты для Git без исходных сигналов и разметки."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from vkr import data
from vkr.evaluation import NO_ESTIMATE
from vkr.report import aggregate


def patient_summary(rows):
    """Сводка own_clean с набором показателей исходного прогона."""
    own = [row for row in rows if row["reference_type"] == "own_clean"]
    if not own:
        raise ValueError("Нет строк own_clean для сводки по пациентам")
    source = own[0]
    for group in aggregate(own, ["patient", "method", "cut"]):
        # В v1 нет счётчиков review/issued и пустое поле означает отсутствие оценки.
        yield {
            key: "" if "issued" not in source and value == NO_ESTIMATE else value
            for key, value in group.items()
            if key == "windows" or key in source
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Каталог результатов (по умолчанию results)",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("docs/results"),
        help="Каталог компактного набора для Git",
    )
    args = parser.parse_args()
    if args.results_dir is not None:
        data.set_paths(args.results_dir)
    T = data.T
    F = data.F
    target = args.target_dir
    target.mkdir(parents=True, exist_ok=True)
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
            records = list(patient_summary(rows))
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
