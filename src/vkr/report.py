"""Микроусреднение по суммам счётчиков, без усреднения процентов."""

import csv
from collections import Counter, defaultdict

from . import data
from .data import table
from .evaluation import div
from .visualization import plt


def aggregate(rows, keys):
    groups: dict = defaultdict(Counter)
    for r in rows:
        acc = groups[tuple(r[k] for k in keys)]
        for (
            field
        ) in "tp fp fn accepted matched proposed reference absolute_ms bad".split():
            acc[field] += float(r[field])
        acc["review"] += float(r.get("review", 0))
        acc["windows"] += 1
    for k, a in sorted(groups.items()):
        tp, fp, fn = a["tp"], a["fp"], a["fn"]
        m, n = a["matched"], a["accepted"]
        yield (
            dict(zip(keys, k))
            | dict(a)
            | dict(
                se=div(tp, tp + fn),
                ppv=div(tp, tp + fp),
                f1=div(2 * tp, 2 * tp + fp + fn),
                mae=div(a["absolute_ms"], m),
                over50=div(a["bad"], m),
                coverage=div(m, a["reference"]),
                retained=div(n, a["proposed"]),
                review_share=div(a["review"], a["proposed"]),
                wrong=div(n - m + a["bad"], n) if "known" in k else None,
            )
        )


def report(mode: str):
    with (data.T / f"{mode}_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = ["reference_type", "method", "cut"]
    for r in rows:
        r["cohort"] = (
            r["patient"]
            if r["patient"].startswith("p")
            else ("model" if r["patient"] == "model" else "apnea")
        )
        r["condition"] = "original" if r["kind"] == "control" else "modified"
    table(
        mode + "_groups.csv",
        list(aggregate(rows, ["cohort", "source", "kind", "target", "level"] + keys)),
    )
    table(mode + "_overall.csv", list(aggregate(rows, ["condition"] + keys)))
    curves = list(
        aggregate(
            [
                r
                for r in rows
                if r["reference_type"] == "own_clean" and r["target"] == "both"
            ],
            ["kind", "level"] + keys,
        )
    )
    table(mode + "_curves.csv", curves)
    methods = sorted({r["method"] for r in curves})
    if not methods:
        return
    titles = {
        "motion": "Движение",
        "contact": "Контакт",
        "weak": "Ослабление",
        "breathing": "Дыхание",
    }
    for method in methods:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for ax, (kind, title) in zip(axes.flat, titles.items()):
            subset = [r for r in curves if r["kind"] == kind and r["method"] == method]
            for level in sorted({r["level"] for r in subset}):
                line = sorted(
                    [r for r in subset if r["level"] == level],
                    key=lambda r: float(r["cut"]),
                )
                ax.plot(
                    [100 * r["coverage"] for r in line],
                    [r["mae"] for r in line],
                    "o-",
                    label=level,
                )
            ax.grid(alpha=0.25)
            ax.set_title(title)
            ax.set_ylabel("MAE, мс")
            ax.set_xlabel("Покрытие RR, %")
        axes[0, 0].legend(title="Уровень", fontsize=8)
        fig.suptitle(f"{method}  •  оба канала  •  ориентир — исходные детекции")
        fig.tight_layout()
        fig.savefig(data.F / f"{mode}_{method}.png", dpi=120)
        plt.close(fig)
