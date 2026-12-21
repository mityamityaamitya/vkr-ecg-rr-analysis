"""Микроусреднение по суммам счётчиков, без усреднения процентов."""

import csv
from collections import Counter, defaultdict

from . import data
from .data import table
from .evaluation import NO_ESTIMATE, ratio_value
from .visualization import plt

COUNT_FIELDS = (
    "tp fp fn accepted issued matched proposed reference absolute_ms bad "
    "review reject breaks"
).split()
METRIC_FIELDS = (
    "se ppv f1 mae over50 coverage retained review_share reject_share wrong"
).split()


def _num(value):
    if value is None:
        return 0.0
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "None", "nan", NO_ESTIMATE):
            return 0.0
        try:
            return float(text)
        except ValueError:
            return 0.0
    try:
        number = float(value)
    except TypeError, ValueError:
        return 0.0
    return number if number == number else 0.0


def _is_number(value) -> bool:
    if value is None or isinstance(value, str):
        return False
    try:
        number = float(value)
    except TypeError, ValueError:
        return False
    return number == number


def aggregate(rows, keys):
    groups: dict = defaultdict(Counter)
    for r in rows:
        acc = groups[tuple(r.get(k, "") for k in keys)]
        for field in COUNT_FIELDS:
            acc[field] += _num(r.get(field, 0))
        acc["windows"] += 1
    for k, a in sorted(groups.items()):
        tp, fp, fn = a["tp"], a["fp"], a["fn"]
        m, n = a["matched"], a["accepted"]
        proposed = a["proposed"]
        review = a["review"]
        reject = a["reject"]
        wrong = ratio_value(n - m + a["bad"], n) if "known" in k else NO_ESTIMATE
        yield (
            dict(zip(keys, k))
            | dict(a)
            | dict(
                se=ratio_value(tp, tp + fn),
                ppv=ratio_value(tp, tp + fp),
                f1=ratio_value(2 * tp, 2 * tp + fp + fn),
                mae=ratio_value(a["absolute_ms"], m),
                over50=ratio_value(a["bad"], m),
                coverage=ratio_value(m, a["reference"]),
                retained=ratio_value(n, proposed),
                review_share=ratio_value(review, proposed),
                reject_share=ratio_value(reject, proposed),
                wrong=wrong,
            )
        )


def report(mode: str):
    with (data.T / f"{mode}_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = [
        "reference_type",
        "method",
        "cut",
        "version",
        "threshold",
        "rejection_mode",
        "ppg_mode",
        "detector",
    ]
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
                line = [
                    r
                    for r in line
                    if _is_number(r["coverage"]) and _is_number(r["mae"])
                ]
                if not line:
                    continue
                ax.plot(
                    [100 * float(r["coverage"]) for r in line],
                    [float(r["mae"]) for r in line],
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
