"""Проверка сохранённых пар RR, порогов и полноты испытаний без чтения исходной БД."""

import csv
import gzip
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from vkr.data import T


def rows(path: Path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def key(r: dict) -> tuple:
    return tuple(r[k] for k in ("id", "kind", "target", "level", "method"))


def validate(mode: str):
    cfg = json.loads((T / f"{mode}.json").read_text())
    threshold = cfg["threshold"]
    peaks = {}
    for r in rows(T / f"{mode}_peaks.csv"):
        seq = [int(x) + int(r["sample"]) for x in r["relative_samples"].split()]
        if seq != sorted(set(seq)) or key(r) in peaks:
            raise ValueError(f"Повтор или нарушение порядка пиков {key(r)}")
        peaks[key(r)] = {b: a for a, b in zip(seq, seq[1:])}
    counts: Counter = Counter()
    accepted: Counter = Counter()
    for r in rows(T / f"{mode}_rr.csv"):
        k = key(r)
        end = int(r["end"])
        prev = peaks[k].pop(end)
        if not isclose(float(r["rr_ms"]), 1000 * (end - prev) / int(r["fs"])):
            raise ValueError(f"Интервал не совпадает с соседними пиками {k}")
        score = float(r["score"])
        if (
            not isfinite(score)
            or not 0 <= score <= 1
            or (score >= threshold) != (r["decision"] == "accept")
        ):
            raise ValueError(f"Ошибка браковки {k}")
        counts[k] += 1
        accepted[k] += int(r["decision"] == "accept")
    for r in rows(T / f"{mode}_metrics.csv"):
        k = key(r)
        if int(r["proposed"]) != counts[k] or (
            float(r["cut"]) == threshold and int(r["accepted"]) != accepted[k]
        ):
            raise ValueError(f"Расхождение метрик {k}")
        if int(r["matched"]) > min(int(r["accepted"]), int(r["reference"])):
            raise ValueError(f"Покрытие {k}")
    groups = {}
    for r in rows(T / f"{mode}_summary.csv"):
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError(f"Группа пересекает выборки {r['group']}")
    print(mode, "RR", counts.total(), "принято", accepted.total())


def validate_streams():
    """Проверить RR сплошного прогона без загрузки таблиц пиков в память."""
    seg = {r["segment"]: r for r in rows(T / "segments.csv")}
    stats: Counter = Counter()
    for row in rows(T / "batch_summary.csv"):
        sid = row["segment"]
        s = seg.get(sid, {"offset": 0, "fs": 100})
        fs = int(s["fs"])
        start = int(s["offset"])
        prev: dict = {}
        with gzip.open(T / "batch" / (sid + ".csv.gz"), "rt") as f:
            it = csv.reader(f)
            if next(it) != ["method", "sample", "rr_ms", "score", "decision"]:
                raise ValueError(f"Некорректные поля {sid}")
            for method, sample, duration, score, why in it:
                t = int(sample)
                if t < start or t <= prev.get(method, -1):
                    raise ValueError(f"Нарушена шкала {sid} {method} {t}")
                stats[method, "peaks"] += 1
                if duration:
                    if (
                        not isclose((t - prev[method]) * 1000 / fs, float(duration))
                        or not 0 <= float(score) <= 1
                    ):
                        raise ValueError(f"Ошибочный RR {sid} {method} {t}")
                    stats[method, "rr"] += 1
                    stats[method, "accepted"] += int(why == "accept")
                prev[method] = t
    print(dict(stats))


if __name__ == "__main__":
    for mode in ("pilot", "batch"):
        validate(mode)
    validate_streams()
