"""Проверка сохранённых пар RR, порогов и полноты испытаний без чтения исходной БД."""

import argparse
import csv
import gzip
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from vkr import data


def rows(path: Path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def key(r: dict) -> tuple:
    return tuple(r[k] for k in ("id", "kind", "target", "level", "method"))


def v2_params(cfg: dict) -> tuple[float, float]:
    params = cfg.get("rejection_v2", {}) if isinstance(cfg, dict) else {}
    accept = float(params.get("accept_threshold", cfg.get("threshold", 0.65)))
    reject = float(params.get("reject_threshold", 0.35))
    return accept, reject


def check_v2_decision(
    decision: str, score: float, accept: float, reject: float, where: str
) -> None:
    if decision not in ("accept", "reject", "review"):
        raise ValueError(f"Неизвестное решение {where}: {decision}")
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Ошибка балла {where}")
    if decision == "accept" and score < accept - 1e-9:
        raise ValueError(f"accept ниже порога {where}")
    if decision == "reject" and score > reject + 1e-9:
        raise ValueError(f"reject выше порога {where}")
    if decision == "review" and score >= accept + 1e-9:
        raise ValueError(f"review выше порога accept {where}")


def validate(mode: str):
    T = data.T
    cfg = json.loads((T / f"{mode}.json").read_text())
    threshold = cfg["threshold"]
    with (T / f"{mode}_rr.csv").open(newline="") as stream:
        rr_fields = csv.DictReader(stream).fieldnames or []
    v2 = "version" in rr_fields
    accept_threshold, reject_threshold = v2_params(cfg)
    peaks = {}
    for r in rows(T / f"{mode}_peaks.csv"):
        seq = [int(x) + int(r["sample"]) for x in r["relative_samples"].split()]
        if seq != sorted(set(seq)) or key(r) in peaks:
            raise ValueError(f"Повтор или нарушение порядка пиков {key(r)}")
        peaks[key(r)] = {b: a for a, b in zip(seq, seq[1:])}
    counts: Counter = Counter()
    accepted: Counter = Counter()
    review: Counter = Counter()
    for r in rows(T / f"{mode}_rr.csv"):
        k = key(r)
        end = int(r["end"])
        prev = peaks[k].pop(end)
        if not isclose(float(r["rr_ms"]), 1000 * (end - prev) / int(r["fs"])):
            raise ValueError(f"Интервал не совпадает с соседними пиками {k}")
        score = float(r["score"])
        if v2:
            check_v2_decision(
                r["decision"], score, accept_threshold, reject_threshold, f"{k} {end}"
            )
            if r.get("version") != "v2":
                raise ValueError(f"Версия не v2 {k}")
            if r.get("ppg_available") not in ("True", "False"):
                raise ValueError(f"ppg_available {k}")
            features = r.get("features", "")
            if not features.startswith("{") or not features.endswith("}"):
                raise ValueError(f"features не JSON {k}")
            json.loads(features)
            legacy = r.get("legacy_score", "")
            if legacy not in ("", "nan", "None"):
                value = float(legacy)
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"legacy_score {k}")
        elif (
            not isfinite(score)
            or not 0 <= score <= 1
            or (score >= threshold) != (r["decision"] == "accept")
        ):
            raise ValueError(f"Ошибка браковки {k}")
        counts[k] += 1
        accepted[k] += int(r["decision"] == "accept")
        review[k] += int(r["decision"] == "review")
    for r in rows(T / f"{mode}_metrics.csv"):
        k = key(r)
        if int(r["proposed"]) != counts[k]:
            raise ValueError(f"Расхождение метрик {k}")
        if float(r["cut"]) == threshold and int(r["accepted"]) != accepted[k]:
            raise ValueError(f"Расхождение метрик {k}")
        if v2 and "review" in r and int(r["review"]) != review[k]:
            raise ValueError(f"Расхождение review {k}")
        if int(r["matched"]) > min(int(r["accepted"]), int(r["reference"])):
            raise ValueError(f"Покрытие {k}")
    groups = {}
    for r in rows(T / f"{mode}_summary.csv"):
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError(f"Группа пересекает выборки {r['group']}")
    if v2:
        print(
            mode,
            "RR",
            counts.total(),
            "принято",
            accepted.total(),
            "review",
            review.total(),
        )
    else:
        print(mode, "RR", counts.total(), "принято", accepted.total())


def validate_streams():
    """Проверить RR сплошного прогона без загрузки таблиц пиков в память."""
    T = data.T
    cfg_path = T / "batch.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    accept_threshold, reject_threshold = v2_params(cfg)
    seg = {r["segment"]: r for r in rows(T / "segments.csv")}
    stats: Counter = Counter()
    legacy_header = ["method", "sample", "rr_ms", "score", "decision"]
    for row in rows(T / "batch_summary.csv"):
        sid = row["segment"]
        s = seg.get(sid, {"offset": 0, "fs": 100})
        fs = int(s["fs"])
        start = int(s["offset"])
        prev: dict = {}
        with gzip.open(T / "batch" / (sid + ".csv.gz"), "rt") as f:
            it = csv.reader(f)
            header = next(it)
            if header == legacy_header:
                v2 = False
            elif header[:5] == legacy_header and "version" in header:
                v2 = True
            else:
                raise ValueError(f"Некорректные поля {sid}")
            for values in it:
                if v2:
                    if len(values) < 10:
                        raise ValueError(f"Короткая строка v2 {sid}")
                    method, sample, duration, score, why = values[:5]
                    reasons, features, legacy_score, version, ppg_available = values[
                        5:10
                    ]
                else:
                    method, sample, duration, score, why = values
                t = int(sample)
                if t < start or t <= prev.get(method, -1):
                    raise ValueError(f"Нарушена шкала {sid} {method} {t}")
                stats[method, "peaks"] += 1
                if duration:
                    if not isclose((t - prev[method]) * 1000 / fs, float(duration)):
                        raise ValueError(f"Ошибочный RR {sid} {method} {t}")
                    value = float(score)
                    if v2:
                        check_v2_decision(
                            why,
                            value,
                            accept_threshold,
                            reject_threshold,
                            f"{sid} {method} {t}",
                        )
                        if version != "v2":
                            raise ValueError(f"Версия не v2 {sid} {method} {t}")
                        if ppg_available not in ("True", "False"):
                            raise ValueError(f"ppg_available {sid} {method} {t}")
                        if not features.startswith("{") or not features.endswith("}"):
                            raise ValueError(f"features не JSON {sid} {method} {t}")
                        if legacy_score not in ("", "nan", "None"):
                            lv = float(legacy_score)
                            if not isfinite(lv) or not 0 <= lv <= 1:
                                raise ValueError(f"legacy_score {sid} {method} {t}")
                    elif not 0 <= value <= 1:
                        raise ValueError(f"Ошибочный RR {sid} {method} {t}")
                    stats[method, "rr"] += 1
                    stats[method, "accepted"] += int(why == "accept")
                    if v2:
                        stats[method, "review"] += int(why == "review")
                prev[method] = t
    print(dict(stats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Каталог результатов (по умолчанию results)",
    )
    args = parser.parse_args()
    if args.results_dir is not None:
        data.set_paths(args.results_dir)
    for mode in ("pilot", "batch"):
        validate(mode)
    validate_streams()


if __name__ == "__main__":
    main()
