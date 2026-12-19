"""Потоковый проход по сегментам и парные испытания выбранных окон."""

import csv
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import T, catalog, header, qrs, read, table
from .detection import METHODS, artificial, detect, intervals, nk_quality
from .evaluation import evaluate
from .noise import variants
from .quality import group, quality
from .rejection import assess, decision, scores
from .visualization import plot


def windows(n: int, width: int):
    return range(0, n - width + 1, width)


def blocks(job):
    """Стыкуем детекции по центру блоков. Последний пик участвует в следующем RR."""
    s, c, folder = job
    fs = s["fs"]
    w = fs * c["seconds"]
    n = s["n"]
    p = Path(s["path"])
    if fs not in c["rates"]:
        raise ValueError(fs)
    names = c["channels"] if s["patient"].startswith("p") else ["ECG"]
    rows = []
    prev: dict = {}
    with gzip.open(folder / (p.name + ".csv.gz"), "wt", compresslevel=2) as out:
        writer = csv.writer(out)
        writer.writerow(["method", "sample", "rr_ms", "score", "decision"])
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
                sc, reasons = assess(x, peaks, fs, False)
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


def compare(s, c, start, kind, out, draw=False):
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
        archive = T.parent / "signals"
        archive.mkdir(exist_ok=True)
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
    for y, scenario, details in variants(x, fs, key, c):
        if kind != "clean" and kind != "artificial" and details:
            break
        tag = dict(**meta, **scenario)
        for det in details:
            out["masks"].append(dict(**tag, **det))
        data = block.copy()
        data[left : left + w] = y
        ppg_ok = y.shape[1] > 1 and quality(y[:, 1], fs, 1, c)["category"] == "clean"
        for method in METHODS:
            peaks = detect(data[:, 0], fs, method) - left
            pred = peaks[(peaks >= 0) & (peaks < w)]
            if not details:
                baseline[method] = pred
            sc, reasons = assess(y, pred, fs, ppg_ok)
            ix, rr = intervals(pred, y[:, 0], fs)
            confidence = np.minimum(sc[ix], sc[ix + 1])
            info = dict(**tag, method=method)
            out["peaks"].append(dict(**info, relative_samples=" ".join(map(str, pred))))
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
                pred = baseline[method]
                ix, rr = intervals(pred, x[:, 0], fs)
                sc = scores(x, pred, fs, ppg_ok)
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


def run(c: dict, pilot: bool, workers: int):
    mode = "pilot" if pilot else "batch"
    folder = T / mode
    folder.mkdir(exist_ok=True)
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
            jobs, executor.map(blocks, [(s, c, folder) for s in jobs], chunksize=1)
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
                compare(s, c, start, label, out, draw)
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
        )
    for name, rows in out.items():
        table(mode + "_" + name + ".csv", rows)
    (T / (mode + ".json")).write_text(json.dumps(c, sort_keys=True))
