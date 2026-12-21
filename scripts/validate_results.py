"""Проверка сохранённых пар RR, порогов и полноты испытаний без чтения исходной БД."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import chain
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from vkr import data
from vkr.config import load_config
from vkr.decision import decide_for_mode, decide_from_features
from vkr.evaluation_v2 import metrics_from_counts
from vkr.next_eval import MODES, sha256_file
from vkr.rejection import (
    mode_ppg_mode,
    mode_threshold,
    mode_version,
    resolve_rejection_mode,
)

ROOT = Path(__file__).resolve().parents[1]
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _read_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def _counts_from_row(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "tp",
        "fp",
        "fn",
        "proposed",
        "issued",
        "matched",
        "reference",
        "absolute_ms",
        "bad",
        "unmatched_accepted",
        "review",
        "reject",
        "breaks",
    )
    counts: dict[str, Any] = {}
    for key in keys:
        raw = row.get(f"count_{key}", row.get(key, 0))
        counts[key] = float(raw) if key == "absolute_ms" else int(float(raw))
    complete = row.get("count_complete", row.get("complete", "False"))
    counts["complete"] = str(complete) in ("True", "true", "1")
    return counts


def _check_metrics(row: dict[str, Any], counts: dict[str, Any], where: str) -> None:
    metrics = metrics_from_counts(counts)
    for name, item in metrics.items():
        num = row.get(f"{name}_num", "")
        den = row.get(f"{name}_den", "")
        status = row.get(f"{name}_status", "")
        exp_num = item["numerator"]
        exp_den = item["denominator"]
        if exp_num is None:
            if num not in ("", "None"):
                raise ValueError(f"{name}_num должно быть пустым {where}")
        elif not isclose(float(num), float(exp_num), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{name}_num {num} != {exp_num} {where}")
        if exp_den is None:
            if den not in ("", "None"):
                raise ValueError(f"{name}_den должно быть пустым {where}")
        elif not isclose(float(den), float(exp_den), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{name}_den {den} != {exp_den} {where}")
        if status != item["status"]:
            raise ValueError(f"{name}_status {status} != {item['status']} {where}")


def _check_partition(row: dict[str, Any], counts: dict[str, Any], where: str) -> None:
    if counts["issued"] + counts["review"] + counts["reject"] != counts["proposed"]:
        raise ValueError(f"Нарушено разбиение issued+review+reject {where}")
    if counts["unmatched_accepted"] != counts["issued"] - counts["matched"]:
        raise ValueError(f"unmatched_accepted != issued - matched {where}")
    if counts["bad"] > counts["matched"]:
        raise ValueError(f"bad > matched {where}")
    if counts["matched"] > min(counts["issued"], counts["reference"]):
        raise ValueError(f"matched > min(issued, reference) {where}")
    if counts["issued"] < 0 or counts["review"] < 0 or counts["reject"] < 0:
        raise ValueError(f"Отрицательный счётчик {where}")


def _check_losses(row: dict[str, Any], where: str) -> None:
    for key in row:
        if not key.startswith("loss_vs_") or not key.endswith("_removed"):
            continue
        base = key[: -len("_removed")]
        removed = int(row[key])
        correct = int(row.get(f"{base}_correct", 0))
        wrong = int(row.get(f"{base}_wrong", 0))
        unknown = int(row.get(f"{base}_unknown", 0))
        if removed != correct + wrong + unknown:
            raise ValueError(f"Потери {base} не разбиваются {where}")


def _expected_mode_meta(mode: str, method: str) -> dict[str, str]:
    if mode == "no_rejection":
        return {
            "version": "no_rejection",
            "rejection_mode": "no_rejection",
            "ppg_mode": "off",
            "detector": method,
        }
    if mode == "legacy":
        return {
            "version": "legacy",
            "rejection_mode": "legacy",
            "ppg_mode": "off",
            "detector": method,
        }
    ppg = {"v2_ecg": "off", "v2_ppg": "on", "v2_auto": "auto"}[mode]
    return {
        "version": "v2",
        "rejection_mode": mode,
        "ppg_mode": ppg,
        "detector": method,
    }


def _check_mode_meta(row: dict[str, Any], grid: list[float], where: str) -> None:
    mode = row.get("mode", "")
    if mode not in MODES:
        raise ValueError(f"Неизвестный режим {mode} {where}")
    threshold = float(row.get("threshold", "nan"))
    if mode == "no_rejection":
        if not isclose(threshold, 0.0, abs_tol=1e-9):
            raise ValueError(f"no_rejection должен иметь порог 0 {where}")
    elif not any(isclose(threshold, t, abs_tol=1e-9) for t in grid):
        raise ValueError(f"Порог {threshold} вне сетки {where}")
    method = row.get("method", "")
    expected = _expected_mode_meta(mode, method)
    for field, value in expected.items():
        actual = row.get(field)
        if field == "detector" and actual is None:
            actual = method
        if actual != value:
            raise ValueError(f"{field}={actual} != {value} {where}")


def _check_manifest(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Нет {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "ok":
        raise ValueError(f"Статус прогона {manifest.get('status')} != ok")
    config_path = Path(manifest["config"])
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    protocol_path = Path(manifest["protocol"])
    if not protocol_path.is_absolute():
        protocol_path = ROOT / protocol_path
    if sha256_file(config_path) != manifest.get("config_sha256"):
        raise ValueError("SHA-256 configs/next.json не совпадает с манифестом")
    if sha256_file(protocol_path) != manifest.get("protocol_sha256"):
        raise ValueError("SHA-256 протокола не совпадает с манифестом")
    config = json.loads(config_path.read_text())
    if manifest.get("threshold_grid") != config.get("threshold_grid"):
        raise ValueError("Сетка порогов в манифесте не совпадает с конфигом")
    if manifest.get("modes") != list(MODES):
        raise ValueError("Режимы в манифесте не совпадают")
    if manifest.get("seed") != config.get("seed"):
        raise ValueError("Seed в манифесте не совпадает")
    snapshot = manifest.get("old_results_snapshot", {})
    if snapshot.get("unchanged") is not True:
        raise ValueError("Старые результаты изменились по снимку манифеста")
    for rel, digest in manifest.get("input_checksums", {}).items():
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise ValueError(f"Нет входного файла {rel}")
        if sha256_file(path) != digest:
            raise ValueError(f"Контрольная сумма входа изменилась: {rel}")
    required = {"apnea", "synthetic", "mimic", "long", "threshold"}
    missing = required - set(manifest.get("stages", {}))
    if missing:
        raise ValueError(f"В манифесте нет этапов: {sorted(missing)}")
    for stage in required:
        if manifest["stages"][stage].get("status") != "ok":
            raise ValueError(f"Этап {stage} не завершён успешно")
    commands = manifest.get("commands")
    if not isinstance(commands, list) or not commands:
        raise ValueError("В манифесте нет полной последовательности commands")
    for command in commands:
        if not isinstance(command, list) or not command:
            raise ValueError("Пустая команда в manifest.commands")
        for token in command:
            if not isinstance(token, str):
                raise ValueError("Нестроковый аргумент команды в манифесте")
            if token.startswith("/") or token.startswith("~"):
                raise ValueError(f"Абсолютный путь в команде манифеста: {token}")
    if manifest.get("command") != commands[-1]:
        raise ValueError("manifest.command не совпадает с последней командой")
    stage_timings = manifest.get("stage_timings")
    if not isinstance(stage_timings, dict):
        raise ValueError("В манифесте нет stage_timings")
    for stage in required:
        item = stage_timings.get(stage)
        if not isinstance(item, dict):
            raise ValueError(f"В stage_timings нет этапа {stage}")
        for field in (
            "status",
            "started_at",
            "finished_at",
            "elapsed_s",
            "processing_mode",
            "command",
        ):
            if field not in item:
                raise ValueError(f"В stage_timings[{stage}] нет поля {field}")
        if item["status"] != "ok":
            raise ValueError(f"Этап {stage} в stage_timings не завершён")
        if item["processing_mode"] not in ("process_pool", "serial"):
            raise ValueError(f"Неизвестный processing_mode этапа {stage}")
    processing_modes = manifest.get("processing_modes")
    if not isinstance(processing_modes, dict):
        raise ValueError("В манифесте нет processing_modes")
    for stage in required:
        if stage not in processing_modes:
            raise ValueError(f"В processing_modes нет этапа {stage}")
    if processing_modes.get("threshold") == "process_pool":
        raise ValueError("processing_mode этапа threshold не должен быть process_pool")
    if stage_timings["threshold"]["processing_mode"] == "process_pool":
        raise ValueError("stage_timings threshold не должен быть process_pool")
    starts = [str(item["started_at"]) for item in stage_timings.values()]
    finishes = [str(item["finished_at"]) for item in stage_timings.values()]
    if manifest.get("started_at") != min(starts):
        raise ValueError("manifest.started_at не покрывает все этапы")
    if manifest.get("finished_at") != max(finishes):
        raise ValueError("manifest.finished_at не покрывает все этапы")
    frozen_path = run_dir / "frozen_params.json"
    if not frozen_path.exists():
        raise ValueError("Нет frozen_params.json для сверки с манифестом")
    frozen = json.loads(frozen_path.read_text())
    if manifest.get("frozen_threshold") != frozen.get("selected_threshold"):
        raise ValueError("manifest.frozen_threshold не совпадает с frozen_params")
    if manifest.get("frozen_mode") != frozen.get("selected_mode"):
        raise ValueError("manifest.frozen_mode не совпадает с frozen_params")
    if manifest.get("frozen_method") != frozen.get("selected_method"):
        raise ValueError("manifest.frozen_method не совпадает с frozen_params")
    if manifest.get("frozen_selected") != frozen.get("selected"):
        raise ValueError("manifest.frozen_selected не совпадает с frozen_params")
    return manifest, config


def _validate_next_apnea(
    run_dir: Path, config: dict[str, Any], manifest: dict[str, Any]
) -> None:
    d = run_dir / "apnea"
    required = [
        "apnea_records.csv",
        "apnea_summary.csv",
        "apnea_reasons.csv",
        "apnea_score_hist.csv",
        "apnea_control_table.csv",
        "apnea_control_check.json",
        "apnea_record_stats.csv",
        "apnea_worst_records.csv",
        "apnea_selected_records.csv",
        "apnea_regression_examples.csv",
        "apnea_direct_check.csv",
        "apnea_leave_one_out.csv",
        "apnea_x02_summary.json",
        "x02_detail_neurokit.csv",
        "x02_detail_xqrs.csv",
        "apnea_error_vs_coverage.png",
    ]
    for name in required:
        if not (d / name).exists():
            raise ValueError(f"Нет файла Apnea {name}")
    grid = [float(v) for v in config["threshold_grid"]]
    records = _read_csv(d / "apnea_records.csv")
    if not records:
        raise ValueError("Пустая таблица apnea_records.csv")
    per_record_intervals: dict[tuple[str, str], int] = {}
    per_record_proposed: dict[tuple[str, str], int] = {}
    for row in records:
        where = f"apnea {row.get('record')} {row.get('method')} {row.get('mode')} {row.get('threshold')}"
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if counts["proposed"] + counts["breaks"] != int(row["n_peaks"]) - 1:
            raise ValueError(f"proposed+breaks != n_peaks-1 {where}")
        if counts["reference"] <= 0:
            raise ValueError(f"Пустой reference {where}")
        per_record_intervals[(row["record"], row["method"])] = int(row["n_peaks"]) - 1
        per_record_proposed[(row["record"], row["method"])] = int(row["count_proposed"])
    per_method_intervals: Counter[str] = Counter()
    for (record, method), n_intervals in per_record_intervals.items():
        per_method_intervals[method] += n_intervals
    summary = _read_csv(d / "apnea_summary.csv")
    if not summary:
        raise ValueError("Пустая таблица apnea_summary.csv")
    for row in summary:
        where = f"apnea summary {row.get('method')} {row.get('mode')} {row.get('threshold')}"
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if counts["reference"] != 2270372:
            raise ValueError(
                f"Знаменатель покрытия {counts['reference']} != 2270372 {where}"
            )
        if int(row["n_records"]) != 70:
            raise ValueError(f"n_records != 70 {where}")
        if counts["proposed"] + counts["breaks"] != per_method_intervals[row["method"]]:
            raise ValueError(f"proposed+breaks != все интервалы метода {where}")
    control = json.loads((d / "apnea_control_check.json").read_text())
    if not control.get("denominator", {}).get("match"):
        raise ValueError("Контрольный знаменатель Apnea не совпал")
    for key, item in control.items():
        if key == "denominator":
            continue
        if not item.get("coverage_match") or not item.get("wrong_match"):
            raise ValueError(f"Контрольная точка Apnea не совпала: {key}")
    control_rows = _read_csv(d / "apnea_control_table.csv")
    if len(control_rows) != 7:
        raise ValueError("В контрольной таблице Apnea не 7 строк")
    for row in control_rows:
        if abs(float(row["actual_coverage"]) - float(row["expected_coverage"])) > 1e-4:
            raise ValueError(f"Покрытие контрольной точки {row}")
        if abs(float(row["actual_wrong"]) - float(row["expected_wrong"])) > 1e-4:
            raise ValueError(f"wrong контрольной точки {row}")
        if int(row["reference"]) != 2270372:
            raise ValueError(f"reference контрольной точки {row}")
    if manifest.get("execution_config"):
        reasons = _read_csv(d / "apnea_reasons.csv")
        allowed_legacy = {"below_legacy_threshold", "insufficient_context"}
        if not reasons or any(
            r["reason"] in ("", "no_reason")
            or (r["mode"] == "legacy" and r["reason"] not in allowed_legacy)
            for r in reasons
        ):
            raise ValueError("Причины Apnea-ECG отсутствуют или смешаны между режимами")
    # x02: переход 35 948 -> 69 и разбиение решений.
    x02 = json.loads((d / "apnea_x02_summary.json").read_text())
    for method in ("neurokit", "xqrs"):
        if method not in x02:
            raise ValueError(f"Нет разбора x02 для {method}")
        item = x02[method]
        n = int(item["n_intervals"])
        for key in (
            "decisions_v2_auto_075",
            "decisions_legacy_065",
            "decisions_v2_auto_065",
            "decisions_v2_ecg_065",
            "decisions_v2_ppg_065",
        ):
            if sum(int(v) for v in item[key].values()) != n:
                raise ValueError(f"x02 {method} {key} не разбивает n_intervals")
        detail = _read_csv(d / f"x02_detail_{method}.csv")
        if len(detail) != n:
            raise ValueError(f"x02 detail {method} != n_intervals")
        if Counter(r["decision_v2_auto_075"] for r in detail) != Counter(
            item["decisions_v2_auto_075"]
        ):
            raise ValueError(f"x02 detail {method} не совпадает с summary")
        legacy_accept = [r for r in detail if r["decision_legacy_065"] == "accept"]
        block = item["legacy_accept_to_v2_auto_075"]
        if int(block["n_legacy_accept"]) != len(legacy_accept):
            raise ValueError(f"x02 {method} n_legacy_accept не совпадает")
        if sum(int(v) for v in block["decisions"].values()) != len(legacy_accept):
            raise ValueError(f"x02 {method} legacy_accept decisions не разбивают")
    x02_nk = next(
        r
        for r in records
        if r["record"] == "x02"
        and r["method"] == "neurokit"
        and r["mode"] == "legacy"
        and isclose(float(r["threshold"]), 0.65, abs_tol=1e-9)
    )
    x02_nk_v2 = next(
        r
        for r in records
        if r["record"] == "x02"
        and r["method"] == "neurokit"
        and r["mode"] == "v2_auto"
        and isclose(float(r["threshold"]), 0.75, abs_tol=1e-9)
    )
    if int(x02_nk["count_matched"]) != 35948:
        raise ValueError("x02 NeuroKit2 legacy matched != 35948")
    if int(x02_nk_v2["count_matched"]) != 69:
        raise ValueError("x02 NeuroKit2 v2_auto 0.75 matched != 69")
    direct = _read_csv(d / "apnea_direct_check.csv")
    if not direct:
        raise ValueError("Пустая таблица apnea_direct_check.csv")
    for row in direct:
        for field in (
            "issued_diff",
            "review_diff",
            "reject_diff",
            "matched_diff",
            "bad_diff",
        ):
            if int(row[field]) != 0:
                raise ValueError(f"Исторический порог != прямой пересчёт: {row}")
    loo = _read_csv(d / "apnea_leave_one_out.csv")
    if not loo:
        raise ValueError("Пустая таблица apnea_leave_one_out.csv")
    excluded = {r["excluded"] for r in loo}
    for name in ("none", "c05", "c06", "c05+c06"):
        if name not in excluded:
            raise ValueError(f"В leave-one-out нет исключения {name}")
    for row in loo:
        counts = {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "proposed": int(row["proposed"]),
            "issued": int(row["issued"]),
            "matched": int(row["matched"]),
            "reference": int(row["reference"]),
            "absolute_ms": 0.0,
            "bad": int(row["bad"]),
            "unmatched_accepted": int(row["issued"]) - int(row["matched"]),
            "review": int(row["review"]),
            "reject": int(row["reject"]),
            "breaks": 0,
            "complete": True,
        }
        metrics = metrics_from_counts(counts)
        if row["coverage"] not in ("", "None"):
            if not isclose(
                float(row["coverage"]),
                float(metrics["coverage"]["value"]),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(f"leave-one-out coverage не совпадает {row}")
        if row["wrong"] not in ("", "None"):
            if not isclose(
                float(row["wrong"]),
                float(metrics["wrong"]["value"]),
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(f"leave-one-out wrong не совпадает {row}")
    selected = {r["record"] for r in _read_csv(d / "apnea_selected_records.csv")}
    for name in ("x02", "x18", "x24", "a11", "a04"):
        if name not in selected:
            raise ValueError(f"В выбранных записях Apnea нет {name}")
    regression = _read_csv(d / "apnea_regression_examples.csv")
    if not regression or {r["record"] for r in regression} != {"x30"}:
        raise ValueError("Регрессионный пример Apnea x30 не найден")
    stats = _read_csv(d / "apnea_record_stats.csv")
    if not stats:
        raise ValueError("Пустая таблица apnea_record_stats.csv")
    for row in stats:
        if int(row["n_records"]) != 70:
            raise ValueError(f"n_records != 70 в apnea_record_stats {row}")
    hist = _read_csv(d / "apnea_score_hist.csv")
    hist_sums: Counter[tuple[str, str]] = Counter()
    for row in hist:
        hist_sums[(row["record"], row["method"])] += int(row["count"])
    for (record, method), proposed in per_record_proposed.items():
        if hist_sums[(record, method)] != proposed:
            raise ValueError(f"Гистограмма оценок {record}/{method} не равна proposed")
    print(
        "next apnea: 70 записей, знаменатель 2 270 372, контрольные точки совпали, "
        "x02 35 948 -> 69"
    )


def _validate_next_synthetic(run_dir: Path, config: dict[str, Any]) -> None:
    d = run_dir / "synthetic"
    if (d / "synthetic_errors.csv").exists():
        raise ValueError("Неполная синтетика после сбоя детектора")
    required = [
        "synthetic_cases.csv",
        "synthetic_summary.csv",
        "synthetic_by_kind.csv",
        "synthetic_dev_grid.csv",
        "synthetic_test_grid.csv",
        "synthetic_error_vs_coverage.png",
    ]
    for name in required:
        if not (d / name).exists():
            raise ValueError(f"Нет файла synthetic {name}")
    grid = [float(v) for v in config["threshold_grid"]]
    rows = _read_csv(d / "synthetic_cases.csv")
    if not rows:
        raise ValueError("Пустая таблица synthetic_cases.csv")
    dev_waves: set[str] = set()
    test_waves: set[str] = set()
    has_noise_correct = False
    raw: dict[tuple[str, str, str, float], Counter] = defaultdict(Counter)
    for row in rows:
        key_grid = (row["split"], row["method"], row["mode"], float(row["threshold"]))
        for field in ("bad", "unmatched_accepted", "matched", "reference"):
            raw[key_grid][field] += int(row[f"count_{field}"])
        where = (
            f"synthetic {row.get('split')} {row.get('wave_id')} "
            f"{row.get('case_type')} {row.get('method')} {row.get('mode')} "
            f"{row.get('threshold')}"
        )
        if row["split"] not in ("dev", "test"):
            raise ValueError(f"Неизвестный split {where}")
        if row["case_type"] not in (
            "peak_corruption",
            "waveform_known_peaks",
            "detector_full",
        ):
            raise ValueError(f"Неизвестный case_type {where}")
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if counts["proposed"] + counts["breaks"] != int(row["n_peaks"]) - 1:
            raise ValueError(f"proposed+breaks != n_peaks-1 {where}")
        corrupted = int(row["corrupted_intervals"])
        accepted_corrupted = int(row["accepted_corrupted"])
        review_corrupted = int(row["review_corrupted"])
        reject_corrupted = int(row["reject_corrupted"])
        accepted_clean = int(row["accepted_clean"])
        review_clean = int(row["review_clean"])
        reject_clean = int(row["reject_clean"])
        if accepted_corrupted + review_corrupted + reject_corrupted != corrupted:
            raise ValueError(f"Разбиение затронутых интервалов {where}")
        if (
            accepted_clean + review_clean + reject_clean
            != counts["proposed"] - corrupted
        ):
            raise ValueError(f"Разбиение чистых интервалов {where}")
        if accepted_corrupted > corrupted:
            raise ValueError(f"accepted_corrupted > corrupted {where}")
        if row["split"] == "dev":
            dev_waves.add(row["wave_id"])
        else:
            test_waves.add(row["wave_id"])
        if (
            row["case_type"] == "waveform_known_peaks"
            and corrupted > 0
            and counts["bad"] == 0
            and counts["unmatched_accepted"] == 0
        ):
            has_noise_correct = True
    if dev_waves & test_waves:
        raise ValueError("Волны dev и test пересекаются")
    if not has_noise_correct:
        raise ValueError("Нет случая «помеха есть, пики верны»")
    summary = _read_csv(d / "synthetic_summary.csv")
    if not summary:
        raise ValueError("Пустая таблица synthetic_summary.csv")
    for row in summary:
        where = (
            f"synthetic summary {row.get('split')} {row.get('case_type')} "
            f"{row.get('method')} {row.get('mode')} {row.get('threshold')}"
        )
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if int(row["n_cases"]) <= 0 or int(row["n_waves"]) <= 0:
            raise ValueError(f"Пустая группа synthetic_summary {where}")
        if int(row["accepted_corrupted"]) > int(row["corrupted_intervals"]):
            raise ValueError(f"accepted_corrupted > corrupted {where}")
    for name, split in (
        ("synthetic_dev_grid.csv", "dev"),
        ("synthetic_test_grid.csv", "test"),
    ):
        grid_rows = _read_csv(d / name)
        if not grid_rows:
            raise ValueError(f"Пустая таблица {name}")
        seen_representations: set[str] = set()
        remaining = {
            (split, detector, mode, t)
            for detector in ("proposals", "neurokit", "xqrs")
            for mode in MODES
            for t in ([0.0] if mode == "no_rejection" else grid)
        }
        for row in grid_rows:
            where = (
                f"{name} {row.get('method')} {row.get('mode')} {row.get('threshold')}"
            )
            if row["split"] != split:
                raise ValueError(f"split != {split} {where}")
            if row["method"] not in ("proposals", "xqrs", "neurokit"):
                raise ValueError(f"Неизвестный method {where}")
            if row["grid_source"] not in (
                "peak_corruption+waveform_known_peaks",
                "detector_full",
            ):
                raise ValueError(f"Неизвестный grid_source {where}")
            representation = row.get("representation")
            if representation not in ("proposals", "detector_full"):
                raise ValueError(f"Неизвестное representation {where}")
            seen_representations.add(representation)
            expected_representation = (
                "proposals" if row["method"] == "proposals" else "detector_full"
            )
            if representation != expected_representation:
                raise ValueError(f"representation не совпадает с method {where}")
            expected_source = (
                "peak_corruption+waveform_known_peaks"
                if representation == "proposals"
                else "detector_full"
            )
            if row["grid_source"] != expected_source:
                raise ValueError(f"grid_source не совпадает с representation {where}")
            _check_mode_meta(row, grid, where)
            errors = int(row["errors"])
            key_grid = (split, row["method"], row["mode"], float(row["threshold"]))
            if key_grid not in remaining or key_grid not in raw:
                raise ValueError(f"Дубликат или нет исходных случаев {where}")
            remaining.remove(key_grid)
            totals = raw[key_grid]
            if errors != totals["bad"] + totals["unmatched_accepted"]:
                raise ValueError(f"Ошибки не совпадают с исходными случаями {where}")
            if not totals["reference"] or not isclose(
                float(row["coverage"]), totals["matched"] / totals["reference"]
            ):
                raise ValueError(f"Покрытие не совпадает с исходными случаями {where}")
            wrong_num = int(row["wrong_num_peak"])
            accepted_corrupted = int(row["accepted_corrupted_wave"])
            # errors — фактические ошибки RR (bad + unmatched_accepted);
            # пересечение с маской помехи в errors не входит.
            if errors != wrong_num:
                raise ValueError(
                    f"errors != wrong_num_peak (фактические ошибки RR) {where}"
                )
            if "rr_errors" in row and row["rr_errors"] not in ("", "None"):
                if int(row["rr_errors"]) != errors:
                    raise ValueError(f"rr_errors != errors {where}")
            if wrong_num < 0 or accepted_corrupted < 0:
                raise ValueError(f"Отрицательные ошибки {where}")
            if int(row["n_peak_cases"]) < 0 or int(row["n_wave_cases"]) < 0:
                raise ValueError(f"Отрицательное число случаев {where}")
        if remaining:
            raise ValueError(f"Пропущены варианты {sorted(remaining)}")
        if seen_representations != {"proposals", "detector_full"}:
            raise ValueError(
                f"{name}: нужны оба представления proposals и detector_full"
            )
    print(
        "next synthetic: dev/test независимы, помеха без ошибки RR присутствует, "
        "сетка порогов согласована"
    )


def _validate_next_mimic(
    run_dir: Path, config: dict[str, Any], manifest: dict[str, Any]
) -> None:
    d = run_dir / "mimic"
    required = [
        "mimic_per_window.csv.gz",
        "mimic_by_record.csv",
        "mimic_by_patient.csv",
        "mimic_by_split.csv",
        "mimic_overall.csv",
        "mimic_by_split_kind_target_level.csv",
        "mimic_by_target.csv",
        "mimic_identity_check.csv",
        "mimic_regression_examples.csv",
        "mimic_error_vs_coverage.png",
    ]
    for name in required:
        if not (d / name).exists():
            raise ValueError(f"Нет файла MIMIC {name}")
    grid = [float(v) for v in config["threshold_grid"]]
    windows = _read_csv(ROOT / "results/v2/20261219-v2/noise/windows.csv")
    window_counts_by_record = Counter(r["record"] for r in windows)
    window_counts_by_patient = Counter(r["patient"] for r in windows)
    window_counts_by_split = Counter(r["split"] for r in windows)
    rows = _read_csv_gz(d / "mimic_per_window.csv.gz")
    if not rows:
        raise ValueError("Пустая таблица mimic_per_window.csv.gz")
    window_ids = {r["window_id"] for r in rows}
    if len(window_ids) != 447:
        raise ValueError(f"Уникальных окон MIMIC {len(window_ids)} != 447")
    for row in rows:
        where = (
            f"mimic {row.get('window_id')} {row.get('kind')} {row.get('variant')} "
            f"{row.get('target')} {row.get('level')} {row.get('method')} "
            f"{row.get('mode')} {row.get('threshold')}"
        )
        if row["target"] not in ("none", "ecg", "ppg", "both"):
            raise ValueError(f"Неизвестный target {where}")
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if counts["proposed"] + counts["breaks"] != int(row["n_peaks"]) - 1:
            raise ValueError(f"proposed+breaks != n_peaks-1 {where}")
        if row["wrong"] != NO_ESTIMATE:
            raise ValueError(f"wrong для MIMIC должен быть «нет оценки» {where}")
        if (
            int(row["accepted_own_clean_correct"])
            + int(row["accepted_own_clean_wrong"])
            + int(row["accepted_own_clean_unknown"])
            != counts["issued"]
        ):
            raise ValueError(f"accepted_own_clean не разбивает issued {where}")
        if row["in_overall_ecg"] != str(row["target"] != "ppg"):
            raise ValueError(f"in_overall_ecg не совпадает с target {where}")
        for field in ("ppg_requested", "ppg_available", "ppg_influenced"):
            if row[field] not in ("True", "False"):
                raise ValueError(f"{field} не bool {where}")
        requested = row["ppg_requested"] == "True"
        available = row["ppg_available"] == "True"
        influenced = row["ppg_influenced"] == "True"
        avail_int = int(row["ppg_available_intervals"])
        infl_int = int(row["ppg_influenced_intervals"])
        interval_count = int(row["ppg_interval_count"])
        if not (0 <= infl_int <= avail_int <= interval_count):
            raise ValueError(f"Нарушен порядок PPG-счётчиков {where}")
        if influenced != (infl_int > 0):
            raise ValueError(f"ppg_influenced не согласован с интервалами {where}")
        if row["mode"] in ("no_rejection", "legacy", "v2_ecg"):
            if requested or available or influenced:
                raise ValueError(f"PPG не должна запрашиваться в {row['mode']} {where}")
            if avail_int or infl_int or interval_count:
                raise ValueError(f"PPG-счётчики должны быть 0 в {row['mode']} {where}")
        elif row["mode"] == "v2_ppg":
            if not requested:
                raise ValueError(f"v2_ppg должен запрашивать PPG {where}")
            if not available and influenced:
                raise ValueError(f"v2_ppg без PPG не может влиять {where}")
            if interval_count != counts["proposed"]:
                raise ValueError(f"v2_ppg ppg_interval_count != proposed {where}")
        else:
            if requested != (row["ppg_ok"] == "True"):
                raise ValueError(f"v2_auto requested != ppg_ok {where}")
            if not requested:
                if available or influenced or avail_int or infl_int or interval_count:
                    raise ValueError(
                        f"v2_auto без запроса PPG имеет PPG-счётчики {where}"
                    )
            else:
                if not available and influenced:
                    raise ValueError(f"v2_auto без PPG не может влиять {where}")
                if interval_count != counts["proposed"]:
                    raise ValueError(f"v2_auto ppg_interval_count != proposed {where}")
    identity = _read_csv(d / "mimic_identity_check.csv")
    if not identity:
        raise ValueError("Пустая таблица mimic_identity_check.csv")
    for row in identity:
        if row["category"] not in ("ppg_vs_clean", "both_vs_ecg"):
            raise ValueError(f"Неизвестная категория identity {row}")
        for field in ("ecg_equal", "peaks_equal", "v2_ecg_equal"):
            if row[field] != "True":
                raise ValueError(f"Нарушена независимость {field} {row}")
    checks = manifest["stages"]["mimic"]["result"]["checks"]
    ppg_rows = [r for r in identity if r["category"] == "ppg_vs_clean"]
    both_rows = [r for r in identity if r["category"] == "both_vs_ecg"]
    if int(checks["ppg_vs_clean_checks"]) != len(ppg_rows):
        raise ValueError("Число проверок ppg_vs_clean не совпадает")
    if int(checks["both_vs_ecg_checks"]) != len(both_rows):
        raise ValueError("Число проверок both_vs_ecg не совпадает")
    if int(checks["ppg_fallback_checks"]) != int(checks["ppg_fallback_equal"]):
        raise ValueError("Fallback v2_ppg не всегда совпал с v2_ecg")
    overall = _read_csv(d / "mimic_overall.csv")
    if not overall:
        raise ValueError("Пустая таблица mimic_overall.csv")
    for row in overall:
        where = f"mimic overall {row.get('method')} {row.get('mode')} {row.get('threshold')}"
        _check_mode_meta(row, grid, where)
        counts = _counts_from_row(row)
        _check_partition(row, counts, where)
        _check_metrics(row, counts, where)
        _check_losses(row, where)
        if int(row["n_windows"]) != 447:
            raise ValueError(f"mimic_overall n_windows != 447 {where}")
        if row["wrong"] != NO_ESTIMATE:
            raise ValueError(f"mimic_overall wrong должен быть «нет оценки» {where}")
    by_split = _read_csv(d / "mimic_by_split.csv")
    if manifest.get("execution_config"):
        expected_sources = Counter((r["split"], r["category"]) for r in windows)
        by_source = _read_csv(d / "mimic_by_source.csv")
        if {(r["split"], r["category"]) for r in by_source} != set(expected_sources):
            raise ValueError("Неполное разбиение MIMIC по качеству источника")
        for row in by_source:
            if int(row["n_windows"]) != expected_sources[row["split"], row["category"]]:
                raise ValueError("Неверное число окон MIMIC по качеству источника")
            _check_partition(row, _counts_from_row(row), "mimic_by_source")
    for row in by_split:
        expected = window_counts_by_split[row["split"]]
        if int(row["n_windows"]) != expected:
            raise ValueError(f"mimic_by_split n_windows != {expected} {row}")
    by_patient = _read_csv(d / "mimic_by_patient.csv")
    for row in by_patient:
        expected = window_counts_by_patient[row["patient"]]
        if int(row["n_windows"]) != expected:
            raise ValueError(f"mimic_by_patient n_windows != {expected} {row}")
    by_record = _read_csv(d / "mimic_by_record.csv")
    for row in by_record:
        expected = window_counts_by_record[row["record"]]
        if int(row["n_windows"]) != expected:
            raise ValueError(f"mimic_by_record n_windows != {expected} {row}")
    by_target = _read_csv(d / "mimic_by_target.csv")
    if not any(r["target"] == "ppg" for r in by_target):
        raise ValueError("В mimic_by_target нет target=ppg")
    by_category = _read_csv(d / "mimic_by_split_kind_target_level.csv")
    if not any(r["target"] == "ppg" for r in by_category):
        raise ValueError("В mimic_by_split_kind_target_level нет target=ppg")
    # Сверка overall с суммой по split/kind/target/level без PPG-only.
    expected_scenarios: Counter[tuple[str, str, str]] = Counter()
    for row in by_category:
        if row["target"] == "ppg":
            continue
        key = (row["method"], row["mode"], row["threshold"])
        expected_scenarios[key] += int(row["n_scenarios"])
    for row in overall:
        key = (row["method"], row["mode"], row["threshold"])
        if int(row["n_scenarios"]) != expected_scenarios[key]:
            raise ValueError(f"mimic_overall n_scenarios не совпадает с суммой {key}")
    regression = _read_csv(d / "mimic_regression_examples.csv")
    if not regression:
        raise ValueError("Пустая таблица mimic_regression_examples.csv")
    if {r["segment"] for r in regression} != {"3346682_0003", "3034224_0060"}:
        raise ValueError("Регрессионные сегменты MIMIC не совпали")
    print(
        "next mimic: 447 окон, 132 dev / 315 test, независимость v2_ecg и "
        "fallback v2_ppg подтверждены"
    )


def _validate_next_long(
    run_dir: Path, config: dict[str, Any], manifest: dict[str, Any]
) -> None:
    d = run_dir / "long"
    required = [
        "long_summary.csv",
        "long_changes.csv",
        "long_changes_summary.csv",
        "long_aggregate_overall.csv",
        "long_aggregate_by_split.csv",
        "long_aggregate_by_patient.csv",
        "long_aggregate_by_record.csv",
        "long_skipped.csv",
        "long_accept_vs_threshold.png",
    ]
    for name in required:
        if not (d / name).exists():
            raise ValueError(f"Нет файла long {name}")
    grid = [float(v) for v in config["threshold_grid"]]
    rows = _read_csv(d / "long_summary.csv")
    if not rows:
        raise ValueError("Пустая таблица long_summary.csv")
    totals: dict[tuple[str, str, float], Counter[str]] = defaultdict(Counter)
    for row in rows:
        where = (
            f"long {row.get('segment')} {row.get('method')} "
            f"{row.get('mode')} {row.get('threshold')}"
        )
        _check_mode_meta(row, grid, where)
        proposed = int(row["proposed"])
        accept = int(row["accept"])
        review = int(row["review"])
        reject = int(row["reject"])
        if accept + review + reject != proposed:
            raise ValueError(f"accept+review+reject != proposed {where}")
        if proposed < 0 or accept < 0 or review < 0 or reject < 0:
            raise ValueError(f"Отрицательный счётчик {where}")
        for field, value in (
            ("accept_share", accept),
            ("review_share", review),
            ("reject_share", reject),
        ):
            if proposed == 0:
                if row[field] not in ("", "None"):
                    raise ValueError(f"{field} при пустом proposed {where}")
            elif not isclose(
                float(row[field]), value / proposed, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(f"{field} не совпадает {where}")
        avail = int(row["ppg_available_intervals"])
        infl = int(row["ppg_influenced_intervals"])
        interval_count = int(row["ppg_interval_count"])
        if not (0 <= infl <= avail <= interval_count):
            raise ValueError(f"Нарушен порядок PPG-счётчиков {where}")
        if row["mode"] in ("no_rejection", "legacy", "v2_ecg"):
            if avail or infl or interval_count:
                raise ValueError(f"PPG-счётчики должны быть 0 в {row['mode']} {where}")
        elif row["mode"] == "v2_ppg":
            if interval_count != proposed:
                raise ValueError(f"v2_ppg ppg_interval_count != proposed {where}")
        else:
            if not (0 <= interval_count <= proposed):
                raise ValueError(
                    f"v2_auto ppg_interval_count вне [0, proposed] {where}"
                )
        key = (row["method"], row["mode"], float(row["threshold"]))
        totals[key]["proposed"] += proposed
        totals[key]["accept"] += accept
        totals[key]["review"] += review
        totals[key]["reject"] += reject
        totals[key]["ppg_available_intervals"] += avail
        totals[key]["ppg_influenced_intervals"] += infl
        totals[key]["ppg_interval_count"] += interval_count
    overall = _read_csv(d / "long_aggregate_overall.csv")
    if not overall:
        raise ValueError("Пустая таблица long_aggregate_overall.csv")
    for row in overall:
        key = (row["method"], row["mode"], float(row["threshold"]))
        total = totals[key]
        for field in (
            "proposed",
            "accept",
            "review",
            "reject",
            "ppg_available_intervals",
            "ppg_influenced_intervals",
            "ppg_interval_count",
        ):
            if int(row[field]) != total[field]:
                raise ValueError(f"long_aggregate_overall {field} не совпадает {key}")
        if int(row["n_segments"]) != 306 or int(row["n_records"]) != 10:
            raise ValueError(f"long_aggregate_overall n_segments/n_records {key}")
    changes = _read_csv(d / "long_changes.csv")
    if not changes:
        raise ValueError("Пустая таблица long_changes.csv")
    for row in changes:
        if float(row["threshold"]) not in (0.65, 0.75):
            raise ValueError(f"long_changes порог не 0.65/0.75 {row}")
        if row["change_type"] not in ("restrict", "permit", "relabel"):
            raise ValueError(f"long_changes change_type {row}")
        if int(row["count"]) <= 0:
            raise ValueError(f"long_changes count <= 0 {row}")
    summary_changes = _read_csv(d / "long_changes_summary.csv")
    if not summary_changes:
        raise ValueError("Пустая таблица long_changes_summary.csv")
    if manifest.get("execution_config"):
        transitions: Counter[tuple[str, float]] = Counter()
        for row in summary_changes:
            if not row["reason"]:
                transitions[row["method"], float(row["threshold"])] += int(row["count"])
        for (method, mode, cut), counters in totals.items():
            if mode == "v2_ppg" and cut in (0.65, 0.75):
                if transitions[method, cut] != counters["ppg_influenced_intervals"]:
                    raise ValueError(
                        f"Влияние PPG расходится с переходами {method} {cut}"
                    )
    change_totals: Counter[tuple[str, str, str, str, str]] = Counter()
    for row in changes:
        key = (
            row["method"],
            row["threshold"],
            row["transition"],
            row["change_type"],
            row["reason"],
        )
        change_totals[key] += int(row["count"])
    for row in summary_changes:
        key = (
            row["method"],
            row["threshold"],
            row["transition"],
            row["change_type"],
            row["reason"],
        )
        if int(row["count"]) != change_totals[key]:
            raise ValueError(f"long_changes_summary не совпадает {key}")
    skipped = _read_csv(d / "long_skipped.csv")
    if not skipped:
        raise ValueError("Пустая таблица long_skipped.csv")
    skipped_by_reason: Counter[str] = Counter()
    for row in skipped:
        if row["reason"] not in ("no_stream", "no_peaks"):
            raise ValueError(f"Неизвестная причина пропуска long: {row}")
        if row["split"] not in ("dev", "test"):
            raise ValueError(f"Неизвестный split пропуска long: {row}")
        skipped_by_reason[row["reason"]] += 1
    long_result = manifest["stages"]["long"]["result"]
    if len(skipped) != int(long_result["skipped"]):
        raise ValueError("long_skipped.csv не совпадает с manifest skipped")
    if dict(skipped_by_reason) != long_result.get("skipped_by_reason"):
        raise ValueError("long_skipped.csv не совпадает с skipped_by_reason")
    print(
        "next long: 306 сегментов, 10 записей, 376 пропусков "
        f"({dict(skipped_by_reason)}), доли решений и изменения PPG согласованы"
    )


def _check_execution_config(
    run_dir: Path, manifest: dict, frozen: dict, selected: dict, config: dict
) -> None:
    path = run_dir / "frozen_config.json"
    digest = sha256_file(path)
    for record in (manifest, frozen):
        if (
            record.get("execution_config") != path.name
            or record.get("execution_sha256") != digest
        ):
            raise ValueError("Нарушена контрольная сумма frozen_config.json")
    execution = load_config(path)
    mode = selected["mode"]
    threshold = selected["threshold"]
    if (
        execution["primary_detector"] != selected["method"]
        or execution["primary_detector"] not in config["detectors"]
        or execution["rejection_mode"] != mode
        or execution["ppg_mode"] != mode_ppg_mode(mode)
        or mode_threshold(execution, mode) != threshold
        or manifest["threshold"] != threshold
    ):
        raise ValueError("Исполняемый режим, детектор или порог расходятся с выбором")
    for field in ("rejection_mode", "ppg_mode", "rejection_v2"):
        if frozen[field] != execution[field]:
            raise ValueError(f"frozen_params {field} не совпадает с frozen_config")
    original = {**execution}
    original.pop("primary_detector")
    for field in ("rejection_mode", "ppg_mode"):
        original[field] = config[field]
    if mode.startswith("v2"):
        original["rejection_v2"] = {
            **original["rejection_v2"],
            "accept_threshold": config["rejection_v2"]["accept_threshold"],
        }
    elif mode == "legacy":
        original["threshold"] = config["threshold"]
    if original != config:
        raise ValueError("В frozen_config изменились параметры вне выбора порога")


def _validate_next_threshold(
    run_dir: Path, config: dict[str, Any], manifest: dict[str, Any]
) -> None:
    selection_path = run_dir / "threshold_selection.json"
    frozen_path = run_dir / "frozen_params.json"
    csv_path = run_dir / "threshold_selection.csv"
    for path in (selection_path, frozen_path, csv_path):
        if not path.exists():
            raise ValueError(f"Нет файла {path.name}")
    selection = json.loads(selection_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    protocol = config["protocol"]
    representations = list(
        protocol.get("representations", ["proposals", "detector_full"])
    )
    primary = str(protocol.get("selection_representation", "detector_full"))
    if selection.get("tie_break") != protocol["tie_break"]:
        raise ValueError("tie_break не совпадает с конфигом")
    if selection.get("mode_order") != [
        "no_rejection",
        "legacy",
        "v2_ecg",
        "v2_ppg",
        "v2_auto",
    ]:
        raise ValueError("mode_order не совпадает с протоколом")
    if selection.get("selection_method") != primary:
        raise ValueError(f"Выбор порога должен идти по {primary}")
    if selection.get("representations") != representations:
        raise ValueError("representations не совпадают с конфигом")
    criterion = str(selection.get("criterion", ""))
    if "bad + unmatched_accepted" not in criterion:
        raise ValueError("Критерий выбора порога не про фактические ошибки RR")
    if "accepted_corrupted_wave" not in criterion:
        raise ValueError("Критерий не отделяет accepted_corrupted_wave")
    if frozen.get("config_sha256") != manifest.get("config_sha256"):
        raise ValueError("frozen_params config_sha256 не совпадает")
    if frozen.get("protocol_sha256") != manifest.get("protocol_sha256"):
        raise ValueError("frozen_params protocol_sha256 не совпадает")
    if frozen.get("min_coverage_default") != protocol["min_coverage_default"]:
        raise ValueError("min_coverage_default не совпадает")
    if frozen.get("min_coverage_variants") != protocol["min_coverage_variants"]:
        raise ValueError("min_coverage_variants не совпадает")
    if frozen.get("tie_break") != protocol["tie_break"]:
        raise ValueError("frozen tie_break не совпадает")
    if frozen.get("mode_order") != selection["mode_order"]:
        raise ValueError("frozen mode_order не совпадает")
    if frozen.get("selection_method") != primary:
        raise ValueError("frozen selection_method не совпадает")
    if frozen.get("representations") != representations:
        raise ValueError("frozen representations не совпадают")
    for field in ("threshold_grid", "detectors", "seed"):
        if frozen.get(field) != config.get(field):
            raise ValueError(f"frozen_params {field} не совпадает с конфигом")
    dev_grid = selection.get("dev_grid", [])
    test_grid = selection.get("test_grid", [])
    if not dev_grid or not test_grid:
        raise ValueError("Пустая сетка dev/test")
    for split, grid_rows in (("dev", dev_grid), ("test", test_grid)):
        source = _read_csv(run_dir / "synthetic" / f"synthetic_{split}_grid.csv")
        for raw, item in zip(source, grid_rows, strict=True):
            if (
                item["method"] != raw["method"]
                or item["mode"] != raw["mode"]
                or float(item["threshold"]) != float(raw["threshold"])
                or int(item["errors"]) != int(raw["errors"])
                or float(item["coverage"]) != float(raw["coverage"])
            ):
                raise ValueError(f"Выбор порога не соответствует сетке {split}")
    mode_rank = {m: i for i, m in enumerate(selection["mode_order"])}

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        key: list[Any] = []
        for item in selection["tie_break"]:
            if item == "errors_asc":
                key.append(int(row["errors"]))
            elif item == "coverage_desc":
                key.append(-float(row["coverage"]))
            elif item == "threshold_asc":
                key.append(float(row["threshold"]))
            elif item == "mode_order":
                key.append(mode_rank[str(row["mode"])])
            else:
                raise ValueError(f"Неизвестное правило {item}")
        return tuple(key)

    def candidates_for(rows: list[dict[str, Any]], min_cov: float, rep: str):
        if rep == "proposals":
            return [
                row
                for row in rows
                if row.get("method") == "proposals"
                and row.get("coverage") is not None
                and float(row["coverage"]) >= float(min_cov)
            ]
        if rep == "detector_full":
            return [
                row
                for row in rows
                if row.get("method") in ("xqrs", "neurokit")
                and row.get("coverage") is not None
                and float(row["coverage"]) >= float(min_cov)
            ]
        raise ValueError(f"Неизвестное представление {rep}")

    for min_cov in protocol["min_coverage_variants"]:
        variant = selection["variants"].get(str(min_cov))
        if variant is None:
            raise ValueError(f"Нет варианта для min_coverage={min_cov}")
        by_rep = variant.get("by_representation", {})
        for rep in representations:
            candidates = candidates_for(dev_grid, min_cov, rep)
            if not candidates:
                raise ValueError(f"Нет кандидатов для min_coverage={min_cov}, {rep}")
            expected = sorted(candidates, key=sort_key)[0]
            rep_variant = by_rep.get(rep)
            if rep_variant is None or rep_variant.get("selected") is None:
                raise ValueError(
                    f"Нет выбранного варианта для min_coverage={min_cov}, {rep}"
                )
            selected = rep_variant["selected"]
            for field in (
                "method",
                "mode",
                "threshold",
                "errors",
                "coverage",
                "accepted_corrupted_wave",
            ):
                if str(selected[field]) != str(expected[field]):
                    raise ValueError(
                        f"Выбор для min_coverage={min_cov}, {rep} не совпадает: {field}"
                    )
            if int(selected["errors"]) != int(selected["wrong_num_peak"]):
                raise ValueError(f"errors != wrong_num_peak в выборе {min_cov}, {rep}")
            if float(selected["coverage"]) < float(min_cov):
                raise ValueError(
                    f"Покрытие выбранного ниже min_coverage={min_cov}, {rep}"
                )
            test_match = next(
                (
                    row
                    for row in test_grid
                    if row["method"] == selected["method"]
                    and row["mode"] == selected["mode"]
                    and isclose(
                        float(row["threshold"]),
                        float(selected["threshold"]),
                        abs_tol=1e-9,
                    )
                ),
                None,
            )
            if test_match is None:
                raise ValueError(f"Нет test-строки для min_coverage={min_cov}, {rep}")
            if rep_variant.get("test") is None:
                raise ValueError(
                    f"Нет test в threshold_selection.json для {min_cov}, {rep}"
                )
            for field in ("errors", "coverage", "accepted_corrupted_wave"):
                if str(rep_variant["test"][field]) != str(test_match[field]):
                    raise ValueError(
                        f"test {field} для min_coverage={min_cov}, {rep} не совпадает"
                    )
        primary_variant = by_rep.get(primary, {})
        if variant.get("selected") != primary_variant.get("selected"):
            raise ValueError(
                f"Основной выбор для min_coverage={min_cov} не совпадает с {primary}"
            )
        if variant.get("test") != primary_variant.get("test"):
            raise ValueError(
                f"Основной test для min_coverage={min_cov} не совпадает с {primary}"
            )
    default_min = str(protocol["min_coverage_default"])
    default_selected = selection["variants"][default_min]["selected"]
    if frozen.get("selected") != default_selected:
        raise ValueError("frozen_params selected не совпадает с выбором по умолчанию")
    if frozen.get("selected_threshold") != default_selected.get("threshold"):
        raise ValueError("frozen_params selected_threshold не совпадает")
    if frozen.get("selected_mode") != default_selected.get("mode"):
        raise ValueError("frozen_params selected_mode не совпадает")
    if frozen.get("selected_method") != default_selected.get("method"):
        raise ValueError("frozen_params selected_method не совпадает")
    if "execution_config" in manifest or "execution_config" in frozen:
        _check_execution_config(run_dir, manifest, frozen, default_selected, config)
    else:
        print(
            "Архивный формат без frozen_config.json. Для ручной проверки нужен новый прогон."
        )
    csv_rows = _read_csv(csv_path)
    expected_rows = len(protocol["min_coverage_variants"]) * len(representations)
    if len(csv_rows) != expected_rows:
        raise ValueError(
            "threshold_selection.csv не по всем вариантам min_coverage и представлениям"
        )
    for row in csv_rows:
        min_cov = float(row["min_coverage"])
        rep = row.get("representation")
        variant = selection["variants"].get(str(min_cov))
        if variant is None:
            raise ValueError(f"Нет варианта для min_coverage={min_cov}")
        rep_variant = variant.get("by_representation", {}).get(rep)
        if rep_variant is None or rep_variant.get("selected") is None:
            raise ValueError(f"Нет варианта для min_coverage={min_cov}, {rep}")
        selected = rep_variant["selected"]
        for field in ("method", "mode", "threshold"):
            if str(row[field]) != str(selected[field]):
                raise ValueError(f"threshold_selection.csv не совпадает {field}")
        if int(row["dev_errors"]) != int(selected["errors"]):
            raise ValueError("threshold_selection.csv dev_errors не совпадает")
        if int(row["dev_accepted_corrupted_wave"]) != int(
            selected["accepted_corrupted_wave"]
        ):
            raise ValueError(
                "threshold_selection.csv dev_accepted_corrupted_wave не совпадает"
            )
    print(
        "next threshold: выбор по min_coverage 0.85/0.80/0.75 для proposals и "
        f"detector_full согласован (основной: {primary}), параметры заморожены"
    )


def validate_next(run_dir: Path) -> None:
    """Проверить полный прогон этапа 2 в results/next/<run_id>."""
    manifest, config = _check_manifest(run_dir)
    _validate_next_apnea(run_dir, config, manifest)
    _validate_next_synthetic(run_dir, config)
    _validate_next_mimic(run_dir, config, manifest)
    _validate_next_long(run_dir, config, manifest)
    _validate_next_threshold(run_dir, config, manifest)
    print(f"next: прогон {run_dir.name} прошёл проверку")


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
    parser.add_argument(
        "--next-dir",
        type=Path,
        default=None,
        help="Каталог полного прогона этапа 2 (results/next/<run_id>)",
    )
    args = parser.parse_args()
    if args.next_dir is not None:
        if args.pilot_only or args.results_dir is not None:
            parser.error("--next-dir используется отдельно от проверки пилота и batch")
        validate_next(args.next_dir)
        return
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
