"""Потоковый проход по сегментам и парные испытания выбранных окон."""

import csv
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import data
from .data import catalog, header, qrs, read, table
from .decision import decide_for_mode
from .detection import METHODS, artificial, detect, intervals, nk_quality
from .evaluation import evaluate
from .noise import variants
from .quality import group, quality
from .rejection import (
    DEFAULT_REJECTION_MODE,
    assess,
    assess_intervals_for_mode,
    decision,
    mode_ppg_mode,
    mode_threshold,
    mode_version,
    resolve_rejection_mode,
)
from .structures import Decision, IntervalFeatures, IntervalResult
from .visualization import plot

STREAM_HEADER = [
    "method",
    "sample",
    "rr_ms",
    "score",
    "decision",
    "reasons",
    "features",
    "legacy_score",
    "version",
    "ppg_available",
    "ppg_requested",
    "ppg_influenced",
    "threshold",
    "rejection_mode",
    "ppg_mode",
    "detector",
    "breaks",
]


def windows(n: int, width: int):
    return range(0, n - width + 1, width)


def _ppg_ok(x: np.ndarray, fs: int, c: dict) -> bool:
    return bool(
        x.ndim > 1
        and x.shape[1] > 1
        and quality(x[:, 1], fs, 1, c)["category"] == "clean"
    )


def _crosses_break(start: int, end: int, breaks: np.ndarray) -> bool:
    if len(breaks) == 0:
        return False
    pos = int(np.searchsorted(breaks, start, side="right"))
    return bool(pos < len(breaks) and breaks[pos] <= end)


def _break_positions(breaks, n: int) -> np.ndarray:
    if breaks is None:
        return np.array([], dtype=int)
    arr = np.asarray(breaks)
    if arr.dtype == bool:
        if len(arr) != n:
            raise ValueError("breaks-маска должна совпадать по длине с сигналом")
        return np.flatnonzero(arr)
    return np.sort(np.asarray(arr, dtype=int))


def _legacy_results(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    c: dict,
    breaks=None,
) -> list[IntervalResult]:
    """Legacy-решения в виде IntervalResult через единую функцию решения."""
    sc, reasons = assess(x, peaks, fs, False)
    ix, rr = intervals(peaks, x[:, 0], fs)
    break_pos = _break_positions(breaks, len(x))
    threshold = float(c["threshold"])
    params = {"accept_threshold": threshold, "reject_threshold": threshold}
    out: list[IntervalResult] = []
    for k, i in enumerate(ix):
        start = int(peaks[i])
        end = int(peaks[i + 1])
        if _crosses_break(start, end, break_pos):
            continue
        score = float(min(sc[i], sc[i + 1]))
        old_label = decision(int(i), sc, reasons, threshold)
        d = decide_for_mode(
            (), score, params, mode="legacy", threshold=threshold, version="legacy"
        )
        decision_obj = Decision(
            label=d.label,
            reasons=(old_label,) if d.label == "reject" else (),
            score=score,
            version="legacy",
        )
        features = IntervalFeatures(
            start=start, end=end, duration_s=float((end - start) / fs)
        )
        out.append(
            IntervalResult(
                start=start,
                end=end,
                duration_s=float((end - start) / fs),
                decision=decision_obj,
                features=features,
                legacy_score=score,
                version="legacy",
                ppg_requested=False,
                ppg_available=False,
                ppg_influenced=False,
            )
        )
    return out


def _assess_block(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    c: dict,
    mode: str,
    *,
    other_peaks: np.ndarray | None = None,
    breaks=None,
    ppg_ok: bool = False,
) -> list[IntervalResult]:
    """Единый helper оценки блока для потока и короткого окна."""
    canonical = resolve_rejection_mode(mode)
    if canonical == "legacy":
        return _legacy_results(x, peaks, fs, c, breaks=breaks)
    return assess_intervals_for_mode(
        x,
        peaks,
        fs,
        canonical,
        c,
        ppg_ok=ppg_ok,
        other_peaks=other_peaks,
        breaks=breaks,
    )


def _chunk_bounds(s: dict, c: dict, chunk_start: int) -> tuple[int, int, int]:
    fs = s["fs"]
    w = fs * c["seconds"]
    n = s["n"]
    chunk_stop = min(n, chunk_start + 20 * w)
    a = max(0, chunk_start - c["context_s"] * fs)
    b = min(n, chunk_stop + c["context_s"] * fs)
    return a, b, chunk_stop


def _detect_chunk_peaks(
    block_data: np.ndarray,
    fs: int,
    method: str,
    a: int,
    chunk_start: int,
    chunk_stop: int,
    previous: int | None = None,
) -> tuple[np.ndarray, int]:
    """При стыковке используем последний пик, уже записанный в поток."""
    all_peaks = detect(block_data[:, 0], fs, method)
    in_chunk = all_peaks[(a + all_peaks >= chunk_start) & (a + all_peaks < chunk_stop)]
    if len(in_chunk) and previous is not None and a <= previous < chunk_start:
        return np.r_[previous - a, in_chunk], 1
    return in_chunk, 0


def _empty_stats() -> dict:
    return {
        "peaks": 0,
        "proposed": 0,
        "accept": 0,
        "review": 0,
        "reject": 0,
        "breaks": 0,
        "by_method": {},
    }


def _add_stats(stats: dict, method: str, field: str, value: int = 1) -> None:
    stats[field] += value
    m = stats["by_method"].setdefault(
        method,
        {"peaks": 0, "proposed": 0, "accept": 0, "review": 0, "reject": 0, "breaks": 0},
    )
    m[field] += value


def blocks_with_stats(job):
    """Стыкуем детекции по центру блоков. Последний пик участвует в следующем RR."""
    s, c, folder, rejection_mode = job
    canonical = resolve_rejection_mode(rejection_mode)
    fs = s["fs"]
    w = fs * c["seconds"]
    n = s["n"]
    p = Path(s["path"])
    if fs not in c["rates"]:
        raise ValueError(fs)
    names = c["channels"] if s["patient"].startswith("p") else ["ECG"]
    rows = []
    prev: dict = {}
    stats = _empty_stats()
    threshold = mode_threshold(c, canonical)
    ppg_mode = mode_ppg_mode(canonical)
    with gzip.open(folder / (p.name + ".csv.gz"), "wt", compresslevel=2) as out:
        writer = csv.writer(out)
        writer.writerow(STREAM_HEADER)
        for start in range(0, n, 20 * w):
            stop = min(n, start + 20 * w)
            a, b, _ = _chunk_bounds(s, c, start)
            x = read(p, a, b, names)
            for t in windows(stop - start, w):
                i = t + start - a
                win = x[i : i + w]
                row = dict(
                    segment=p.name, start=t + start, absolute=s["offset"] + t + start
                )
                for j in range(len(names)):
                    row.update(
                        {
                            ("ecg_" if j == 0 else "ppg_") + k: v
                            for k, v in quality(win[:, j], fs, j, c).items()
                        }
                    )
                rows.append(row)
            method_peaks: dict[str, tuple[np.ndarray, int]] = {}
            for method in METHODS:
                peaks, join = _detect_chunk_peaks(
                    x, fs, method, a, start, stop, prev.get(method)
                )
                if not len(peaks):
                    continue
                prev[method] = int(peaks[-1]) + a
                method_peaks[method] = (peaks, join)
            ppg_ok = _ppg_ok(x, fs, c) if canonical in ("v2_ppg", "v2_auto") else False
            for method, (peaks, join) in method_peaks.items():
                others = [
                    method_peaks[m][0]
                    for m in METHODS
                    if m != method and m in method_peaks
                ]
                other_peaks = np.concatenate(others) if others else None
                results = _assess_block(
                    x,
                    peaks,
                    fs,
                    c,
                    canonical,
                    other_peaks=other_peaks,
                    breaks=None,
                    ppg_ok=ppg_ok,
                )
                by_end = {int(r.end): r for r in results}
                ix, rr = intervals(peaks, x[:, 0], fs)
                durations = dict(zip(ix + 1, rr))
                for j in range(int(join), len(peaks)):
                    sample_abs = s["offset"] + a + int(peaks[j])
                    _add_stats(stats, method, "peaks")
                    result = by_end.get(int(peaks[j])) if j in durations else None
                    if result is not None:
                        writer.writerow(
                            [
                                method,
                                sample_abs,
                                durations.get(j, ""),
                                result.decision.score
                                if result.decision.score is not None
                                else "",
                                result.decision.label,
                                "|".join(result.decision.reasons),
                                json.dumps(
                                    asdict(result.features),
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                                result.legacy_score
                                if result.legacy_score is not None
                                else "",
                                result.version,
                                result.ppg_available,
                                result.ppg_requested,
                                result.ppg_influenced,
                                threshold,
                                canonical,
                                ppg_mode,
                                method,
                                0,
                            ]
                        )
                        _add_stats(stats, method, "proposed")
                        _add_stats(stats, method, result.decision.label)
                    else:
                        writer.writerow(
                            [
                                method,
                                sample_abs,
                                "",
                                "",
                                "start_or_gap",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                threshold,
                                canonical,
                                ppg_mode,
                                method,
                                1,
                            ]
                        )
                        _add_stats(stats, method, "breaks")
    return rows, stats


def blocks(job):
    """Совместимая обёртка: возвращает только строки качества окон."""
    rows, _ = blocks_with_stats(job)
    return rows


def figures(s, c):
    p = Path(s["path"])
    fs = s["fs"]
    _, n, h = header(p)
    names = [v[-1] for v in h]
    labels = [v[-1] + " " + (v[2].split("/")[-1] if "/" in v[2] else "mV") for v in h]
    x = read(p, 0, n, names)
    for duration in [n, 600 * fs, 30 * fs, 5 * fs]:
        plot(
            Path(f"overview_{p.name}_{duration}.png"),
            s["record"] + " / " + p.name,
            x[:duration],
            fs,
            s["offset"],
            labels,
            c["bands"],
        )


def compare(
    s,
    c,
    start,
    kind,
    out,
    draw=False,
    rejection_mode=DEFAULT_REJECTION_MODE,
):
    canonical = resolve_rejection_mode(rejection_mode)
    fs = s["fs"]
    w = fs * c["seconds"]
    key = f"{s['segment']}_{start}"
    origin = s["offset"] + start
    meta = dict(
        patient=s["patient"],
        record=s["record"],
        id=key,
        sample=origin,
        fs=fs,
        source=kind,
    )
    truth = None
    previous: dict[str, int] = {}
    if kind == "artificial":
        x, truth = artificial(fs, c["seconds"])
        block = x
        left = 0
        a = 0
        chunk_start = 0
        chunk_stop = w
    else:
        p = Path(s["path"])
        chunk_start = (start // (20 * w)) * (20 * w)
        if chunk_start:
            # Восстанавливаем тот же стык, что и при последовательном проходе.
            # Помехи внутри проверяемого окна не меняют уже выданный пик.
            prev_start = chunk_start - 20 * w
            pa, pb, _ = _chunk_bounds(s, c, prev_start)
            before = read(
                p, pa, pb, c["channels"] if s["patient"].startswith("p") else ["ECG"]
            )
            for method in METHODS:
                prev_peaks, _ = _detect_chunk_peaks(
                    before, fs, method, pa, prev_start, chunk_start
                )
                if len(prev_peaks):
                    previous[method] = pa + int(prev_peaks[-1])
        a, b, chunk_stop = _chunk_bounds(s, c, chunk_start)
        block = read(
            p,
            a,
            b,
            c["channels"] if s["patient"].startswith("p") else ["ECG"],
        )
        left = start - a
        x = block[left : left + w]
        if x.shape[1] == 1:
            ann = qrs(p)
            truth = ann[(ann >= start) & (ann < start + w)] - start
        out["nk"].append(dict(**meta, quality=json.dumps(nk_quality(x, fs))))
    labels = ["II, мВ", "PLETH, NU"] if x.shape[1] == 2 else ["ЭКГ, мВ"]
    if kind in ("clean", "artificial"):
        archive = data.signals_dir()
        archive.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            archive / (key + ".npz"),
            fs=fs,
            sample=origin,
            **{
                f"{v['kind']}_{v['target']}_{v['level']}": y
                for y, v, _ in variants(x, fs, key, c)
            },
        )
    baseline = {}
    baseline_results: dict[str, dict[str, Any]] = {}
    threshold = mode_threshold(c, canonical)
    ppg_mode = mode_ppg_mode(canonical)
    version = mode_version(canonical)
    for y, scenario, details in variants(x, fs, key, c):
        if kind != "clean" and kind != "artificial" and details:
            break
        tag = dict(**meta, **scenario)
        for det in details:
            out["masks"].append(dict(**tag, **det))
        block_data = block.copy()
        block_data[left : left + w] = y
        ppg_ok = (
            _ppg_ok(block_data, fs, c) if canonical in ("v2_ppg", "v2_auto") else False
        )
        method_peaks: dict[str, tuple[np.ndarray, int]] = {}
        method_preds: dict[str, np.ndarray] = {}
        for method in METHODS:
            peaks, join = _detect_chunk_peaks(
                block_data, fs, method, a, chunk_start, chunk_stop, previous.get(method)
            )
            method_peaks[method] = (peaks, join)
            pred = peaks[(a + peaks >= start) & (a + peaks < start + w)] - left
            method_preds[method] = pred
        for method in METHODS:
            pred = method_preds[method]
            if not details:
                baseline[method] = pred
            others = [
                method_peaks[m][0] for m in METHODS if m != method and m in method_peaks
            ]
            other_peaks = np.concatenate(others) if others else None
            peaks = method_peaks[method][0]
            results = _assess_block(
                block_data,
                peaks,
                fs,
                c,
                canonical,
                other_peaks=other_peaks,
                breaks=None,
                ppg_ok=ppg_ok,
            )
            by_end = {int(r.end): r for r in results}
            ix, rr = intervals(pred, y[:, 0], fs)
            ix_set = set(int(i) for i in ix)
            rr_by_i = {int(i): float(rr[k]) for k, i in enumerate(ix)}
            info = dict(**tag, method=method)
            out["peaks"].append(dict(**info, relative_samples=" ".join(map(str, pred))))
            for i in range(max(0, len(pred) - 1)):
                end_rel = int(pred[i + 1])
                result = by_end.get(left + end_rel)
                if i in ix_set and result is not None:
                    out["rr"].append(
                        dict(
                            **info,
                            end=origin + end_rel,
                            rr_ms=rr_by_i[i],
                            score=result.decision.score,
                            decision=result.decision.label,
                            reasons="|".join(result.decision.reasons),
                            features=json.dumps(
                                asdict(result.features),
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                            legacy_score=result.legacy_score,
                            version=result.version,
                            ppg_available=result.ppg_available,
                            ppg_requested=result.ppg_requested,
                            ppg_influenced=result.ppg_influenced,
                            threshold=threshold,
                            rejection_mode=canonical,
                            ppg_mode=ppg_mode,
                            detector=method,
                            breaks=0,
                        )
                    )
                else:
                    out["rr"].append(
                        dict(
                            **info,
                            end=origin + end_rel,
                            rr_ms="",
                            score="",
                            decision="start_or_gap",
                            reasons="",
                            features="",
                            legacy_score="",
                            version="",
                            ppg_available="",
                            ppg_requested="",
                            ppg_influenced="",
                            threshold=threshold,
                            rejection_mode=canonical,
                            ppg_mode=ppg_mode,
                            detector=method,
                            breaks=1,
                        )
                    )
            valid_ix = []
            valid_rr = []
            score_arr = []
            reasons_arr = []
            labels_arr = []
            for k, i in enumerate(ix):
                result = by_end.get(left + int(pred[i + 1]))
                if result is None:
                    continue
                valid_ix.append(int(i))
                valid_rr.append(float(rr[k]))
                score_arr.append(result.decision.score)
                reasons_arr.append(result.decision.reasons)
                labels_arr.append(result.decision.label)
            breaks_count = max(0, len(pred) - 1) - len(valid_ix)
            if not details:
                baseline_results[method] = {
                    "ix": np.asarray(valid_ix, dtype=int),
                    "rr": np.asarray(valid_rr, dtype=float),
                    "score": score_arr,
                    "reasons": reasons_arr,
                    "labels": labels_arr,
                    "breaks": breaks_count,
                }
            if truth is not None:
                ref = truth
                reference = "known" if kind == "artificial" else "qrs"
            elif details:
                ref = baseline[method]
                reference = "own_clean"
            else:
                continue
            for result in evaluate(
                ref,
                pred,
                fs,
                np.asarray(valid_ix, dtype=int),
                np.asarray(valid_rr, dtype=float),
                score_arr,
                c,
                kind == "artificial",
                reasons=reasons_arr,
                mode=canonical,
                threshold=threshold,
                breaks=breaks_count,
                version=version,
                rejection_mode=canonical,
                ppg_mode=ppg_mode,
                detector=method,
            ):
                out["metrics"].append(dict(**info, reference_type=reference, **result))
        if not details:
            if truth is not None:
                out["peaks"].append(
                    dict(
                        **tag,
                        method=reference,
                        relative_samples=" ".join(map(str, truth)),
                    )
                )
            for method in METHODS[1:]:
                base = baseline_results[method]
                for result in evaluate(
                    baseline[METHODS[0]],
                    baseline[method],
                    fs,
                    base["ix"],
                    base["rr"],
                    base["score"],
                    c,
                    False,
                    reasons=base["reasons"],
                    mode=canonical,
                    threshold=threshold,
                    breaks=base["breaks"],
                    version=version,
                    rejection_mode=canonical,
                    ppg_mode=ppg_mode,
                    detector=method,
                ):
                    out["metrics"].append(
                        dict(
                            **tag,
                            method=method,
                            reference_type="vs_" + METHODS[0],
                            **result,
                        )
                    )
            for peak in baseline[METHODS[0]]:
                out["review"].append(
                    dict(
                        **meta,
                        proposal=origin + peak,
                        origin=METHODS[0],
                        corrected="",
                        action="",
                        reviewer="",
                    )
                )
            if draw:
                plot(
                    Path(key + ".png"),
                    key + " / " + kind,
                    x,
                    fs,
                    origin,
                    labels,
                    c["bands"],
                    peaks=baseline[METHODS[0]],
                )
        elif (
            draw
            and scenario["target"] == "both"
            and scenario["level"] == c["levels"][-1]
        ):
            plot(
                Path(key + "_" + scenario["kind"] + ".png"),
                key + " / " + scenario["kind"],
                x,
                fs,
                origin,
                labels,
                c["bands"],
                other=y,
            )


def _merge_stats(total: dict, part: dict) -> None:
    for key in ("peaks", "proposed", "accept", "review", "reject", "breaks"):
        total[key] += int(part.get(key, 0))
    for method, values in part.get("by_method", {}).items():
        target = total["by_method"].setdefault(
            method,
            {
                "peaks": 0,
                "proposed": 0,
                "accept": 0,
                "review": 0,
                "reject": 0,
                "breaks": 0,
            },
        )
        for key in ("peaks", "proposed", "accept", "review", "reject", "breaks"):
            target[key] += int(values.get(key, 0))


def run(
    c: dict,
    pilot: bool,
    workers: int,
    rejection_mode: str = DEFAULT_REJECTION_MODE,
):
    canonical = resolve_rejection_mode(rejection_mode)
    mode = "pilot" if pilot else "batch"
    folder = data.T / mode
    folder.mkdir(parents=True, exist_ok=True)
    records, segments = catalog(c["channels"])
    eligible = {r["record"] for r in records if r["eligible"]}
    jobs = [
        s
        for s in segments
        if s["record"] in eligible
        and s["status"] in ("ok", "partial")
        and (not pilot or s["segment"] == c["pilot"])
    ]
    if pilot and (
        len(jobs) != 1 or jobs[0]["valid"] != 3015875 or jobs[0]["fs"] != 125
    ):
        raise ValueError("pilot")
    for line in Path("../data/apnea-ecg/RECORDS").read_text().splitlines():
        name = line.strip()
        if not name or name.endswith("r") or (pilot and name != "a01"):
            continue
        p = Path("../data/apnea-ecg") / name
        fs, n, _ = header(p)
        jobs.append(
            dict(
                segment=name,
                record=name,
                patient=name,
                path=str(p),
                fs=fs,
                n=n,
                offset=0,
            )
        )
    if pilot:
        from .visualization import master_view

        master_view(jobs[0]["record"], segments, c["channels"])
        for s in jobs:
            figures(s, c)
    out: dict = {
        name: [] for name in ["masks", "metrics", "peaks", "rr", "review", "nk"]
    }
    pool: dict = {}
    summary = []
    counters = _empty_stats()
    with ProcessPoolExecutor(workers) as executor:
        for s, (rows, stats) in zip(
            jobs,
            executor.map(
                blocks_with_stats,
                [(s, c, folder, canonical) for s in jobs],
                chunksize=1,
            ),
        ):
            _merge_stats(counters, stats)
            key, split = group(s["patient"], c["development"])
            summary.append(
                dict(
                    record=s["record"],
                    segment=s["segment"],
                    group=key,
                    split=split,
                    windows=len(rows),
                    tail=s["n"] % (s["fs"] * c["seconds"]),
                )
            )
            if not rows:
                continue
            table(mode + "/" + s["segment"] + ".csv", rows)
            for row in rows:
                cats = {row["ecg_category"], row.get("ppg_category", "clean")}
                label = next(
                    z for z in ["unusable", "noisy", "uncertain", "clean"] if z in cats
                )
                if label == "unusable":
                    continue
                bucket = pool.setdefault((s["record"], label), [])
                if len(bucket) < (15 if pilot else c["sources"]):
                    bucket.append((s, row["start"]))
    table(mode + "_summary.csv", summary)
    logging.info("Окон %d", sum(v["windows"] for v in summary))
    for (record, label), items in pool.items():
        for i, (s, start) in enumerate(items):
            draw = (
                pilot
                and s["segment"] == c["pilot"]
                and (label != "uncertain" or i == 0)
            )
            if draw and i >= c["sources"]:
                w = s["fs"] * c["seconds"]
                x = read(Path(s["path"]), start, start + w, c["channels"])
                plot(
                    Path(f"{s['segment']}_{start}.png"),
                    s["segment"] + " / " + label,
                    x,
                    s["fs"],
                    s["offset"] + start,
                    ["II, мВ", "PLETH, NU"],
                    c["bands"],
                )
            elif i < c["sources"]:
                compare(s, c, start, label, out, draw, canonical)
    for fs in c["rates"]:
        compare(
            dict(
                patient="model", record="model", segment=f"model{fs}", fs=fs, offset=0
            ),
            c,
            0,
            "artificial",
            out,
            True,
            canonical,
        )
    for name, rows in out.items():
        table(mode + "_" + name + ".csv", rows)
    (data.T / (mode + ".json")).write_text(json.dumps(c, sort_keys=True))
    return {
        "records": len(records),
        "segments": len(segments),
        "windows": sum(v["windows"] for v in summary),
        "jobs": len(jobs),
        "rejection_mode": canonical,
        "threshold": mode_threshold(c, canonical),
        "ppg_mode": mode_ppg_mode(canonical),
        "detectors": list(METHODS),
        "version": mode_version(canonical),
        "counters": counters,
    }
