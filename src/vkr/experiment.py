"""Потоковый проход по сегментам и парные испытания выбранных окон."""

import csv
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import data
from .data import catalog, header, qrs, read, table
from .detection import METHODS, artificial, detect, intervals, nk_quality
from .evaluation import evaluate
from .interval_rejection import assess_intervals
from .noise import variants
from .quality import group, quality
from .rejection import assess_mode, decision
from .visualization import plot


def windows(n: int, width: int):
    return range(0, n - width + 1, width)


def blocks(job):
    """Стыкуем детекции по центру блоков. Последний пик участвует в следующем RR."""
    s, c, folder, rejection_mode = job
    fs = s["fs"]
    w = fs * c["seconds"]
    n = s["n"]
    p = Path(s["path"])
    if fs not in c["rates"]:
        raise ValueError(fs)
    names = c["channels"] if s["patient"].startswith("p") else ["ECG"]
    rows = []
    prev: dict = {}
    v2 = rejection_mode == "v2"
    header = ["method", "sample", "rr_ms", "score", "decision"]
    if v2:
        header += ["reasons", "features", "legacy_score", "version", "ppg_available"]
    with gzip.open(folder / (p.name + ".csv.gz"), "wt", compresslevel=2) as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for start in range(0, n, 20 * w):
            stop = min(n, start + 20 * w)
            a = max(0, start - c["context_s"] * fs)
            b = min(n, stop + c["context_s"] * fs)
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
            if v2:
                method_peaks: dict[str, tuple[np.ndarray, bool]] = {}
                for method in METHODS:
                    peaks = detect(x[:, 0], fs, method)
                    peaks = peaks[(a + peaks >= start) & (a + peaks < stop)]
                    if not len(peaks):
                        continue
                    last = prev.get(method)
                    join = last is not None and last >= a
                    if join:
                        peaks = np.r_[last - a, peaks]
                    prev[method] = int(peaks[-1]) + a
                    method_peaks[method] = (peaks, join)
                ppg_ok = (
                    x.shape[1] > 1 and quality(x[:, 1], fs, 1, c)["category"] == "clean"
                )
                for method, (peaks, join) in method_peaks.items():
                    others = [
                        method_peaks[m][0]
                        for m in METHODS
                        if m != method and m in method_peaks
                    ]
                    other_peaks = np.concatenate(others) if others else None
                    results = assess_intervals(
                        x,
                        peaks,
                        fs,
                        c,
                        other_peaks=other_peaks,
                        breaks=None,
                        ppg_ok=ppg_ok,
                    )
                    by_end = {r.end: r for r in results}
                    ix, rr = intervals(peaks, x[:, 0], fs)
                    durations = dict(zip(ix + 1, rr))
                    for j in range(int(join), len(peaks)):
                        result = by_end.get(int(peaks[j])) if j in durations else None
                        if result is not None:
                            writer.writerow(
                                [
                                    method,
                                    s["offset"] + a + peaks[j],
                                    durations.get(j, ""),
                                    result.decision.score,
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
                                ]
                            )
                        else:
                            writer.writerow(
                                [
                                    method,
                                    s["offset"] + a + peaks[j],
                                    "",
                                    "",
                                    "start_or_gap",
                                    "",
                                    "",
                                    "",
                                    "",
                                    "",
                                ]
                            )
            else:
                for method in METHODS:
                    peaks = detect(x[:, 0], fs, method)
                    peaks = peaks[(a + peaks >= start) & (a + peaks < stop)]
                    if not len(peaks):
                        continue
                    last = prev.get(method)
                    join = last is not None and last >= a
                    if join:
                        peaks = np.r_[last - a, peaks]
                    prev[method] = int(peaks[-1]) + a
                    sc, reasons = assess_mode(x, peaks, fs, False, rejection_mode)
                    ix, rr = intervals(peaks, x[:, 0], fs)
                    durations = dict(zip(ix + 1, rr))
                    for j in range(int(join), len(peaks)):
                        value = min(sc[j - 1], sc[j])
                        writer.writerow(
                            [
                                method,
                                s["offset"] + a + peaks[j],
                                durations.get(j, ""),
                                round(value, 4) if j in durations else "",
                                decision(j - 1, sc, reasons, c["threshold"])
                                if j in durations
                                else "start_or_gap",
                            ]
                        )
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


def compare(s, c, start, kind, out, draw=False, rejection_mode="legacy"):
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
    left = 0
    if kind == "artificial":
        x, truth = artificial(fs, c["seconds"])
        block = x
    else:
        p = Path(s["path"])
        left = min(start, c["context_s"] * fs)
        block = read(
            p,
            start - left,
            min(s["n"], start + w + c["context_s"] * fs),
            c["channels"] if s["patient"].startswith("p") else ["ECG"],
        )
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
    baseline_v2 = {}
    v2 = rejection_mode == "v2"
    for y, scenario, details in variants(x, fs, key, c):
        if kind != "clean" and kind != "artificial" and details:
            break
        tag = dict(**meta, **scenario)
        for det in details:
            out["masks"].append(dict(**tag, **det))
        block_data = block.copy()
        block_data[left : left + w] = y
        ppg_ok = y.shape[1] > 1 and quality(y[:, 1], fs, 1, c)["category"] == "clean"
        if v2:
            method_preds = {}
            for method in METHODS:
                peaks = detect(block_data[:, 0], fs, method) - left
                method_preds[method] = peaks[(peaks >= 0) & (peaks < w)]
            for method in METHODS:
                pred = method_preds[method]
                if not details:
                    baseline[method] = pred
                others = [method_preds[m] for m in METHODS if m != method]
                other_peaks = np.concatenate(others) if others else None
                results = assess_intervals(
                    y,
                    pred,
                    fs,
                    c,
                    other_peaks=other_peaks,
                    breaks=None,
                    ppg_ok=ppg_ok,
                )
                by_end = {r.end: r for r in results}
                ix, rr = intervals(pred, y[:, 0], fs)
                info = dict(**tag, method=method)
                out["peaks"].append(
                    dict(**info, relative_samples=" ".join(map(str, pred)))
                )
                confidence: list[float] = []
                decision_labels: list[str] = []
                kept_ix: list[int] = []
                kept_rr: list[float] = []
                for i, d in zip(ix, rr):
                    result = by_end.get(int(pred[i + 1]))
                    if result is None:
                        continue
                    kept_ix.append(int(i))
                    kept_rr.append(float(d))
                    confidence.append(
                        float(result.decision.score)
                        if result.decision.score is not None
                        else 0.0
                    )
                    decision_labels.append(result.decision.label)
                    out["rr"].append(
                        dict(
                            **info,
                            end=origin + pred[i + 1],
                            rr_ms=d,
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
                        )
                    )
                ix = np.asarray(kept_ix, dtype=int)
                rr = np.asarray(kept_rr, dtype=float)
                confidence_arr = np.asarray(confidence, dtype=float)
                labels_arr = np.asarray(decision_labels, dtype=object)
                if not details:
                    baseline_v2[method] = (ix, rr, confidence_arr, labels_arr)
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
                    ix,
                    rr,
                    confidence_arr,
                    c,
                    kind == "artificial",
                    labels=labels_arr,
                ):
                    out["metrics"].append(
                        dict(**info, reference_type=reference, **result)
                    )
        else:
            for method in METHODS:
                peaks = detect(block_data[:, 0], fs, method) - left
                pred = peaks[(peaks >= 0) & (peaks < w)]
                if not details:
                    baseline[method] = pred
                sc, reasons = assess_mode(y, pred, fs, ppg_ok, rejection_mode)
                ix, rr = intervals(pred, y[:, 0], fs)
                confidence = np.minimum(sc[ix], sc[ix + 1])
                info = dict(**tag, method=method)
                out["peaks"].append(
                    dict(**info, relative_samples=" ".join(map(str, pred)))
                )
                for i, d, v in zip(ix, rr, confidence):
                    out["rr"].append(
                        dict(
                            **info,
                            end=origin + pred[i + 1],
                            rr_ms=d,
                            score=v,
                            decision=decision(i, sc, reasons, c["threshold"]),
                        )
                    )
                if truth is not None:
                    ref = truth
                    reference = "known" if kind == "artificial" else "qrs"
                elif details:
                    ref = baseline[method]
                    reference = "own_clean"
                else:
                    continue
                for result in evaluate(
                    ref, pred, fs, ix, rr, confidence, c, kind == "artificial"
                ):
                    out["metrics"].append(
                        dict(**info, reference_type=reference, **result)
                    )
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
                if v2:
                    ix, rr, confidence_arr, labels_arr = baseline_v2[method]
                    for result in evaluate(
                        baseline[METHODS[0]],
                        baseline[method],
                        fs,
                        ix,
                        rr,
                        confidence_arr,
                        c,
                        False,
                        labels=labels_arr,
                    ):
                        out["metrics"].append(
                            dict(
                                **tag,
                                method=method,
                                reference_type="vs_" + METHODS[0],
                                **result,
                            )
                        )
                else:
                    pred = baseline[method]
                    ix, rr = intervals(pred, x[:, 0], fs)
                    sc = assess_mode(x, pred, fs, ppg_ok, rejection_mode)[0]
                    for result in evaluate(
                        baseline[METHODS[0]],
                        pred,
                        fs,
                        ix,
                        rr,
                        np.minimum(sc[ix], sc[ix + 1]),
                        c,
                        False,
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


def run(c: dict, pilot: bool, workers: int, rejection_mode: str = "legacy"):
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
    with ProcessPoolExecutor(workers) as executor:
        for s, rows in zip(
            jobs,
            executor.map(
                blocks,
                [(s, c, folder, rejection_mode) for s in jobs],
                chunksize=1,
            ),
        ):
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
                compare(s, c, start, label, out, draw, rejection_mode)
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
            rejection_mode,
        )
    for name, rows in out.items():
        table(mode + "_" + name + ".csv", rows)
    (data.T / (mode + ".json")).write_text(json.dumps(c, sort_keys=True))
    return {
        "records": len(records),
        "segments": len(segments),
        "windows": sum(v["windows"] for v in summary),
        "jobs": len(jobs),
    }
