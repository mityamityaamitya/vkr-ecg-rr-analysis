"""Проверка сохранённых пар RR, порогов и полноты испытаний без чтения исходной БД."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import chain
from math import isclose, isfinite
from pathlib import Path

from vkr import data
from vkr.decision import decide_for_mode, decide_from_features
from vkr.rejection import (
    mode_ppg_mode,
    mode_threshold,
    mode_version,
    resolve_rejection_mode,
)

NO_ESTIMATE = "нет оценки"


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


def _parse_score(raw: str) -> float | None:
    if raw in ("", "None", "nan"):
        return None
    return float(raw)


def check_v2_decision(
    decision: str,
    score: float | None,
    accept: float,
    reject: float,
    where: str,
    reasons: str = "",
) -> None:
    if decision not in ("accept", "reject", "review"):
        raise ValueError(f"Неизвестное решение {where}: {decision}")
    reason_list = [part for part in reasons.split("|") if part]
    if score is None:
        if "insufficient_context" not in reason_list:
            raise ValueError(f"нет insufficient_context {where}")
    else:
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Ошибка балла {where}")
    expected = decide_from_features(
        reason_list,
        score,
        {"accept_threshold": accept, "reject_threshold": reject},
    ).label
    if decision != expected:
        raise ValueError(
            f"Решение {decision} не совпадает с единой функцией ({expected}) {where}"
        )


def check_legacy_decision(
    decision: str, score: float | None, threshold: float, where: str
) -> None:
    if decision not in ("accept", "reject"):
        raise ValueError(f"Неизвестное legacy-решение {where}: {decision}")
    if score is None or not isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Ошибка legacy-балла {where}")
    expected = "accept" if score >= threshold else "reject"
    if decision != expected:
        raise ValueError(f"Legacy-решение {decision} != {expected} {where}")


def _check_no_estimate(row: dict, where: str) -> None:
    if int(row.get("matched", 0)) == 0:
        for field in ("mae", "over50"):
            if row.get(field) != NO_ESTIMATE:
                raise ValueError(
                    f"{field} при пустом знаменателе не «нет оценки» {where}"
                )
    if int(row.get("accepted", 0)) == 0 and row.get("wrong") != NO_ESTIMATE:
        raise ValueError(f"wrong при пустом знаменателе не «нет оценки» {where}")
    if int(row.get("proposed", 0)) == 0:
        for field in ("retained", "review_share", "reject_share"):
            if row.get(field) != NO_ESTIMATE:
                raise ValueError(f"{field} при пустом proposed не «нет оценки» {where}")
    if int(row.get("reference", 0)) == 0 and row.get("coverage") != NO_ESTIMATE:
        raise ValueError(f"coverage при пустом reference не «нет оценки» {where}")


def _validate_new_schema(
    mode: str, cfg: dict, rr_fields: list[str], metrics_fields: list[str]
):
    T = data.T
    metrics_rows = list(rows(T / f"{mode}_metrics.csv"))
    meta_path = T / f"{mode}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    rejection_mode = meta.get("rejection_mode")
    if not rejection_mode and metrics_rows:
        rejection_mode = metrics_rows[0].get("rejection_mode")
    if not rejection_mode:
        raise ValueError(f"Не удалось определить rejection_mode для {mode}")
    expected_mode = resolve_rejection_mode(rejection_mode)
    expected_threshold = mode_threshold(cfg, expected_mode)
    expected_ppg_mode = mode_ppg_mode(expected_mode)
    expected_version = mode_version(expected_mode)
    _, reject_threshold = v2_params(cfg)
    if expected_mode == "legacy":
        reject_threshold = expected_threshold
    cuts_by_key: dict[tuple, set[float]] = defaultdict(set)
    for r in metrics_rows:
        for field in (
            "cut",
            "threshold",
            "version",
            "rejection_mode",
            "ppg_mode",
            "detector",
            "breaks",
            "reject",
            "review",
            "accepted",
            "proposed",
        ):
            if field not in r:
                raise ValueError(f"В метриках нет поля {field} {mode}")
        k = key(r)
        cut = float(r["cut"])
        if not isclose(cut, float(r["threshold"]), abs_tol=1e-9):
            raise ValueError(
                f"Подпись порога cut={cut} != threshold={r['threshold']} {k}"
            )
        if r["rejection_mode"] != expected_mode:
            raise ValueError(
                f"rejection_mode {r['rejection_mode']} != {expected_mode} {k}"
            )
        if r["version"] != expected_version:
            raise ValueError(f"version {r['version']} != {expected_version} {k}")
        if r["ppg_mode"] != expected_ppg_mode:
            raise ValueError(f"ppg_mode {r['ppg_mode']} != {expected_ppg_mode} {k}")
        if r["detector"] != r["method"]:
            raise ValueError(f"detector {r['detector']} != method {r['method']} {k}")
        accepted = int(r["accepted"])
        review = int(r["review"])
        reject = int(r["reject"])
        proposed = int(r["proposed"])
        breaks = int(r["breaks"])
        if accepted < 0 or review < 0 or reject < 0 or proposed < 0 or breaks < 0:
            raise ValueError(f"Отрицательный счётчик {k}")
        if accepted + review + reject != proposed:
            raise ValueError(
                f"Нарушено разбиение accepted+review+reject={accepted + review + reject} "
                f"!= proposed={proposed} {k}"
            )
        if expected_mode == "no_rejection" or cut == 0.0:
            if accepted != proposed or review != 0 or reject != 0:
                raise ValueError(f"Без браковки должны быть все accept {k}")
        _check_no_estimate(r, f"{k} cut={cut}")
        cuts_by_key[k].add(cut)
    if not any(
        isclose(float(r["cut"]), expected_threshold, abs_tol=1e-9) for r in metrics_rows
    ):
        raise ValueError(f"Нет строки основного порога {expected_threshold} для {mode}")
    peaks = {}
    for r in rows(T / f"{mode}_peaks.csv"):
        seq = [int(x) + int(r["sample"]) for x in r["relative_samples"].split()]
        if seq != sorted(set(seq)) or key(r) in peaks:
            raise ValueError(f"Повтор или нарушение порядка пиков {key(r)}")
        peaks[key(r)] = {b: a for a, b in zip(seq, seq[1:])}
    counts_by_cut: dict[tuple, Counter] = defaultdict(Counter)
    breaks_by_key: Counter = Counter()
    for r in rows(T / f"{mode}_rr.csv"):
        k = key(r)
        end = int(r["end"])
        if k not in peaks or end not in peaks[k]:
            raise ValueError(f"Интервал не привязан к пикам {k} {end}")
        prev = peaks[k].pop(end)
        method = r["method"]
        where = f"{k} {end}"
        if r["decision"] == "start_or_gap":
            if r.get("rr_ms", "") != "":
                raise ValueError(f"У разрыва не должно быть rr_ms {where}")
            if int(r.get("breaks", 0)) != 1:
                raise ValueError(f"У разрыва breaks должен быть 1 {where}")
            breaks_by_key[k] += 1
            continue
        if r.get("rr_ms", "") == "":
            raise ValueError(f"Нет rr_ms у интервала {where}")
        if not isclose(float(r["rr_ms"]), 1000 * (end - prev) / int(r["fs"])):
            raise ValueError(f"Интервал не совпадает с соседними пиками {where}")
        if int(r.get("breaks", 0)) != 0:
            raise ValueError(f"У интервала breaks должен быть 0 {where}")
        if r.get("version") != expected_version:
            raise ValueError(f"Версия {r.get('version')} != {expected_version} {where}")
        if not isclose(float(r["threshold"]), expected_threshold, abs_tol=1e-9):
            raise ValueError(f"Порог {r['threshold']} != {expected_threshold} {where}")
        if r.get("rejection_mode") != expected_mode:
            raise ValueError(f"rejection_mode {r.get('rejection_mode')} {where}")
        if r.get("ppg_mode") != expected_ppg_mode:
            raise ValueError(f"ppg_mode {r.get('ppg_mode')} {where}")
        if r.get("detector") != method:
            raise ValueError(f"detector {r.get('detector')} != {method} {where}")
        for field in ("ppg_available", "ppg_requested", "ppg_influenced"):
            if r.get(field) not in ("True", "False"):
                raise ValueError(f"{field} {where}")
        features = r.get("features", "")
        if not features.startswith("{") or not features.endswith("}"):
            raise ValueError(f"features не JSON {where}")
        json.loads(features)
        legacy = r.get("legacy_score", "")
        if legacy not in ("", "nan", "None"):
            value = float(legacy)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"legacy_score {where}")
        score = _parse_score(r["score"])
        reasons = r.get("reasons", "")
        if expected_mode == "no_rejection":
            if r["decision"] != "accept":
                raise ValueError(f"no_rejection должен быть accept {where}")
        elif expected_mode == "legacy":
            check_legacy_decision(r["decision"], score, expected_threshold, where)
        else:
            check_v2_decision(
                r["decision"],
                score,
                expected_threshold,
                reject_threshold,
                where,
                reasons,
            )
        for cut in cuts_by_key.get(k, {expected_threshold}):
            if cut == 0.0 or expected_mode == "no_rejection":
                label = "accept"
            else:
                label = decide_for_mode(
                    [part for part in reasons.split("|") if part],
                    score,
                    {"accept_threshold": cut, "reject_threshold": reject_threshold},
                    mode=expected_mode,
                    threshold=cut,
                ).label
            counts_by_cut[(k, cut)][label] += 1
            counts_by_cut[(k, cut)]["proposed"] += 1
    for r in metrics_rows:
        k = key(r)
        cut = float(r["cut"])
        counts = counts_by_cut.get((k, cut), Counter())
        if int(r["proposed"]) != counts["proposed"]:
            raise ValueError(f"Расхождение proposed {k} cut={cut}")
        if int(r["accepted"]) != counts["accept"]:
            raise ValueError(f"Расхождение accepted {k} cut={cut}")
        if int(r["review"]) != counts["review"]:
            raise ValueError(f"Расхождение review {k} cut={cut}")
        if int(r["reject"]) != counts["reject"]:
            raise ValueError(f"Расхождение reject {k} cut={cut}")
        if int(r["breaks"]) != breaks_by_key[k]:
            raise ValueError(f"Расхождение breaks {k} cut={cut}")
        if int(r["matched"]) > min(int(r["accepted"]), int(r["reference"])):
            raise ValueError(f"Покрытие {k}")
    groups = {}
    for r in rows(T / f"{mode}_summary.csv"):
        if groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError(f"Группа пересекает выборки {r['group']}")
    total = Counter()
    for counts in counts_by_cut.values():
        total.update(counts)
    print(
        mode,
        "RR",
        total["proposed"],
        "принято",
        total["accept"],
        "review",
        total["review"],
        "reject",
        total["reject"],
        "разрывов",
        sum(breaks_by_key.values()),
    )


def validate(mode: str):
    T = data.T
    cfg = json.loads((T / f"{mode}.json").read_text())
    threshold = cfg["threshold"]
    with (T / f"{mode}_rr.csv").open(newline="") as stream:
        rr_fields = csv.DictReader(stream).fieldnames or []
    with (T / f"{mode}_metrics.csv").open(newline="") as stream:
        metrics_fields = csv.DictReader(stream).fieldnames or []
    new_schema = (
        "threshold" in rr_fields
        and "rejection_mode" in rr_fields
        and "breaks" in rr_fields
        and "threshold" in metrics_fields
        and "reject" in metrics_fields
        and "breaks" in metrics_fields
    )
    if new_schema:
        _validate_new_schema(mode, cfg, rr_fields, metrics_fields)
        return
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
        raw_score = r["score"]
        if v2 and raw_score in ("", "None", "nan"):
            score: float | None = None
        else:
            score = float(raw_score)
        if v2:
            check_v2_decision(
                r["decision"],
                score,
                accept_threshold,
                reject_threshold,
                f"{k} {end}",
                r.get("reasons", ""),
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


def _stream_header_kind(header: list[str]) -> str:
    if "threshold" in header and "rejection_mode" in header and "breaks" in header:
        return "new"
    if (
        header[:5] == ["method", "sample", "rr_ms", "score", "decision"]
        and "version" in header
    ):
        return "old_v2"
    if header == ["method", "sample", "rr_ms", "score", "decision"]:
        return "old_legacy"
    raise ValueError(f"Некорректные поля {header}")


def validate_streams(mode: str = "batch"):
    """Проверить RR сплошного прогона без загрузки таблиц пиков в память."""
    T = data.T
    cfg_path = T / f"{mode}.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    accept_threshold, reject_threshold = v2_params(cfg)
    seg = {r["segment"]: r for r in rows(T / "segments.csv")}
    stats: Counter = Counter()
    meta_path = T / f"{mode}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    expected_mode = None
    expected_threshold = None
    expected_ppg_mode = None
    expected_version = None
    for row in rows(T / f"{mode}_summary.csv"):
        sid = row["segment"]
        s = seg.get(sid, {"offset": 0, "fs": 100})
        fs = int(s["fs"])
        start = int(s["offset"])
        prev: dict = {}
        with gzip.open(T / mode / (sid + ".csv.gz"), "rt") as f:
            it = csv.reader(f)
            header = next(it)
            kind = _stream_header_kind(header)
            if kind == "new":
                if expected_mode is None:
                    rejection_mode = meta.get("rejection_mode")
                    if not rejection_mode:
                        first = next(it, None)
                        if first is None:
                            continue
                        rejection_mode = first[header.index("rejection_mode")]
                        it = chain((first,), it)
                    expected_mode = resolve_rejection_mode(rejection_mode)
                    expected_threshold = mode_threshold(cfg, expected_mode)
                    expected_ppg_mode = mode_ppg_mode(expected_mode)
                    expected_version = mode_version(expected_mode)
                    if expected_mode == "legacy":
                        reject_threshold = expected_threshold
                for values in it:
                    if len(values) < len(header):
                        raise ValueError(f"Короткая строка {sid}")
                    rec = dict(zip(header, values))
                    method = rec["method"]
                    t = int(rec["sample"])
                    if t < start or t <= prev.get(method, -1):
                        raise ValueError(f"Нарушена шкала {sid} {method} {t}")
                    stats[method, "peaks"] += 1
                    where = f"{sid} {method} {t}"
                    if rec["decision"] == "start_or_gap":
                        if rec["rr_ms"] != "":
                            raise ValueError(f"У разрыва rr_ms {where}")
                        if int(rec["breaks"]) != 1:
                            raise ValueError(f"У разрыва breaks {where}")
                        stats[method, "breaks"] += 1
                        prev[method] = t
                        continue
                    if rec["rr_ms"] == "":
                        raise ValueError(f"Нет rr_ms {where}")
                    if not isclose((t - prev[method]) * 1000 / fs, float(rec["rr_ms"])):
                        raise ValueError(f"Ошибочный RR {where}")
                    if int(rec["breaks"]) != 0:
                        raise ValueError(f"У интервала breaks {where}")
                    if rec["version"] != expected_version:
                        raise ValueError(f"Версия {rec['version']} {where}")
                    if not isclose(
                        float(rec["threshold"]), expected_threshold, abs_tol=1e-9
                    ):
                        raise ValueError(f"Порог {rec['threshold']} {where}")
                    if rec["rejection_mode"] != expected_mode:
                        raise ValueError(
                            f"rejection_mode {rec['rejection_mode']} {where}"
                        )
                    if rec["ppg_mode"] != expected_ppg_mode:
                        raise ValueError(f"ppg_mode {rec['ppg_mode']} {where}")
                    if rec["detector"] != method:
                        raise ValueError(f"detector {rec['detector']} {where}")
                    for field in ("ppg_available", "ppg_requested", "ppg_influenced"):
                        if rec[field] not in ("True", "False"):
                            raise ValueError(f"{field} {where}")
                    if not rec["features"].startswith("{") or not rec[
                        "features"
                    ].endswith("}"):
                        raise ValueError(f"features не JSON {where}")
                    if rec["legacy_score"] not in ("", "nan", "None"):
                        lv = float(rec["legacy_score"])
                        if not isfinite(lv) or not 0 <= lv <= 1:
                            raise ValueError(f"legacy_score {where}")
                    score = _parse_score(rec["score"])
                    if expected_mode == "no_rejection":
                        if rec["decision"] != "accept":
                            raise ValueError(f"no_rejection должен быть accept {where}")
                    elif expected_mode == "legacy":
                        check_legacy_decision(
                            rec["decision"], score, expected_threshold, where
                        )
                    else:
                        check_v2_decision(
                            rec["decision"],
                            score,
                            expected_threshold,
                            reject_threshold,
                            where,
                            rec["reasons"],
                        )
                    stats[method, "rr"] += 1
                    stats[method, "accepted"] += int(rec["decision"] == "accept")
                    stats[method, "review"] += int(rec["decision"] == "review")
                    stats[method, "reject"] += int(rec["decision"] == "reject")
                    prev[method] = t
                continue
            v2 = kind == "old_v2"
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
                    if v2 and score in ("", "None", "nan"):
                        value: float | None = None
                    else:
                        value = float(score)
                    if v2:
                        check_v2_decision(
                            why,
                            value,
                            accept_threshold,
                            reject_threshold,
                            f"{sid} {method} {t}",
                            reasons,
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
    manifest_path = T.parent / "manifest.json"
    if expected_mode and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("action") == mode and manifest.get("counters"):
            for key, field in (
                ("peaks", "peaks"),
                ("proposed", "rr"),
                ("accept", "accepted"),
                ("review", "review"),
                ("reject", "reject"),
                ("breaks", "breaks"),
            ):
                total = sum(v for (_, name), v in stats.items() if name == field)
                if total != manifest["counters"].get(key):
                    raise ValueError(f"{mode} {key} в потоке и манифесте не совпадает")
    print(dict(stats))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Проверить окна и поток пилота без batch",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Каталог результатов (по умолчанию results)",
    )
    args = parser.parse_args()
    if args.results_dir is not None:
        data.set_paths(args.results_dir)
    if args.pilot_only:
        validate("pilot")
        validate_streams("pilot")
        return
    for mode in ("pilot", "batch"):
        validate(mode)
    validate_streams()


if __name__ == "__main__":
    main()
