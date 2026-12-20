"""Потоковый отбор окон MIMIC по третям записи.

Каталог читается из results/tables (или сканируется только по заголовкам),
чтобы не перезаписывать старые таблицы. Окна не пересекают границы сегментов
и третей; выбор без возвращения детерминирован seed из конфигурации.
"""

from __future__ import annotations

import csv
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import data as data_mod
from .quality import group, quality


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def load_catalog(tables: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Читает records.csv/segments.csv, не вызывая data.catalog (он пишет таблицы)."""
    tables = Path("results/tables") if tables is None else Path(tables)
    rec_path = tables / "records.csv"
    seg_path = tables / "segments.csv"
    if rec_path.is_file() and seg_path.is_file():
        records: list[dict] = []
        with rec_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                row["fs"] = int(row["fs"])
                row["n"] = int(row["n"])
                row["total_h"] = float(row["total_h"])
                row["max_h"] = float(row["max_h"])
                row["eligible"] = _parse_bool(row["eligible"])
                records.append(row)
        segments: list[dict] = []
        with seg_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                row["fs"] = int(row["fs"])
                row["offset"] = int(row["offset"])
                row["n"] = int(row["n"])
                row["valid"] = int(row["valid"] or 0)
                row["longest"] = int(row["longest"] or 0)
                segments.append(row)
        return records, segments
    return scan_catalog()


def scan_catalog(root: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Резервное чтение каталога только по заголовкам, без записи таблиц."""
    root = data_mod.ROOT if root is None else Path(root)
    records: list[dict] = []
    segments: list[dict] = []
    for master in sorted(root.glob("p*/p*/p*-*.hea")):
        if master.stem.endswith("n"):
            continue
        lines = master.read_text().splitlines()
        fs = int(lines[0].split()[2])
        off = 0
        rec = master.stem
        patient = master.parent.name
        for line in lines[1:]:
            if not line.strip() or line.startswith("#"):
                continue
            sid, length = line.split()[:2]
            n = int(length)
            p = master.parent / sid
            status = "layout" if not n else "gap"
            names: list[str] = []
            if n and sid != "~":
                try:
                    rate, num, a = data_mod.header(p)
                    if (rate, num) != (fs, n):
                        raise ValueError("header")
                    names = [v[-1] for v in a]
                    status = "ok"
                except (ValueError, OSError) as exc:
                    status = str(exc)
            segments.append(
                dict(
                    patient=patient,
                    record=rec,
                    fs=fs,
                    segment=sid,
                    path=str(p),
                    offset=off,
                    n=n,
                    status=status,
                    channels="|".join(names),
                    cal="",
                    valid=n if status == "ok" else 0,
                    longest=0,
                    sha="",
                )
            )
            off += n
        records.append(
            dict(
                patient=patient,
                record=rec,
                fs=fs,
                n=off,
                total_h=0.0,
                max_h=0.0,
                duplicate="",
                eligible=off >= 3 * 3600 * fs,
            )
        )
    return records, segments


def thirds(n: int, k: int = 3) -> list[tuple[int, int]]:
    if k <= 0:
        raise ValueError("k must be positive")
    bounds = [i * n // k for i in range(k + 1)]
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def _third_of(start: int, stop: int, parts: list[tuple[int, int]]) -> int | None:
    for idx, (lo, hi) in enumerate(parts):
        if start >= lo and stop <= hi:
            return idx
    return None


def _seed_int(seed: int, *parts: Any) -> int:
    text = "/".join(str(v) for v in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def _quality_config(c: dict) -> dict:
    q = dict(c)
    if isinstance(c.get("quality"), dict):
        q.update(c["quality"])
    return q


def _combined_quality(
    win: np.ndarray, fs: int, qc: dict
) -> tuple[str, str, dict, dict]:
    q0 = quality(win[:, 0], fs, 0, qc)
    q1 = quality(win[:, 1], fs, 1, qc)
    cats = [q0["category"], q1["category"]]
    if "unusable" in cats:
        cat = "unusable"
    elif "noisy" in cats:
        cat = "noisy"
    elif "uncertain" in cats:
        cat = "uncertain"
    else:
        cat = "clean"
    reasons = [q["reason"] for q in (q0, q1) if q["reason"]]
    reason = "|".join(dict.fromkeys(reasons))
    return cat, reason, q0, q1


def _row(
    record: dict,
    segment: dict,
    split: str,
    third: int,
    start: int,
    stop: int,
    fs: int,
    cat: str,
    reason: str,
    q0: dict,
    q1: dict,
    seed: int,
) -> dict:
    row: dict[str, Any] = dict(
        patient=record["patient"],
        record=record["record"],
        split=split,
        third=third,
        category=cat,
        reason=reason,
        segment=segment["segment"],
        segment_offset=int(segment["offset"]),
        start=int(start),
        stop=int(stop),
        absolute_start=int(segment["offset"]) + int(start),
        absolute_stop=int(segment["offset"]) + int(stop),
        fs=int(fs),
        duration_s=(stop - start) / fs,
        seed=seed,
    )
    for prefix, q in (("ecg", q0), ("ppg", q1)):
        for key in (
            "category",
            "reason",
            "missing",
            "flat",
            "rail",
            "span",
            "drift",
            "high",
            "similarity",
            "ambiguous",
        ):
            row[f"{prefix}_{key}"] = q.get(key)
    return row


def _scan_segment(
    record: dict,
    segment: dict,
    split: str,
    c: dict,
    seed: int,
    quotas: dict[str, int],
    chunk_windows: int,
    qc: dict,
    parts: list[tuple[int, int]],
    states: dict,
    counts: dict,
) -> int:
    fs = int(segment["fs"])
    sampling = c.get("sampling", {})
    window_s = float(sampling.get("window_s", c.get("seconds", 30)))
    w = int(round(window_s * fs))
    seg_n = int(segment["n"])
    seg_off = int(segment["offset"])
    if seg_n < w or w <= 0:
        return 0
    channels = list(c.get("channels", ["II", "PLETH"]))
    seg_channels = str(segment.get("channels", "")).split("|")
    if not all(ch in seg_channels for ch in channels):
        return 0
    p = Path(segment["path"])
    total_windows = (seg_n - w) // w + 1
    scanned = 0
    k0 = 0
    while k0 < total_windows:
        k1 = min(total_windows, k0 + chunk_windows)
        local_start = k0 * w
        local_stop = k1 * w
        x = data_mod.read(p, local_start, local_stop, channels)
        for k in range(k0, k1):
            start = seg_off + k * w
            stop = start + w
            third = _third_of(start, stop, parts)
            if third is None:
                continue
            local = k * w - local_start
            win = x[local : local + w]
            if len(win) < w:
                continue
            cat, reason, q0, q1 = _combined_quality(win, fs, qc)
            scanned += 1
            key = (record["record"], third, cat)
            counts[key] = counts.get(key, 0) + 1
            if cat in quotas:
                state = states.get(key)
                if state is None:
                    state = {
                        "found": 0,
                        "items": [],
                        "quota": quotas[cat],
                        "rng": np.random.default_rng(
                            _seed_int(seed, record["record"], third, cat)
                        ),
                    }
                    states[key] = state
                state["found"] += 1
                item = _row(
                    record,
                    segment,
                    split,
                    third,
                    start,
                    stop,
                    fs,
                    cat,
                    reason,
                    q0,
                    q1,
                    seed,
                )
                if len(state["items"]) < state["quota"]:
                    state["items"].append(item)
                else:
                    j = int(state["rng"].integers(0, state["found"]))
                    if j < state["quota"]:
                        state["items"][j] = item
        k0 = k1
    return scanned


def sample_windows(
    c: dict,
    records: list[dict],
    segments: list[dict],
    *,
    seed: int | None = None,
) -> tuple[list[dict], list[dict], dict]:
    seed = int(c.get("seed", 20261219)) if seed is None else int(seed)
    sampling = c.get("sampling", {})
    window_s = float(sampling.get("window_s", c.get("seconds", 30)))
    k = int(sampling.get("thirds", 3))
    quotas = {
        "clean": int(sampling.get("clean_per_third", 10)),
        "noisy": int(sampling.get("noisy_per_third", 5)),
    }
    chunk_windows = int(sampling.get("chunk_windows", 20))
    qc = _quality_config(c)
    development = str(c.get("development", "p000107"))
    eligible = [r for r in records if r.get("eligible") and not r.get("duplicate")]
    seg_by_rec: dict[str, list[dict]] = {}
    for seg in segments:
        seg_by_rec.setdefault(seg["record"], []).append(seg)
    states: dict = {}
    counts: dict = {}
    per_record: list[dict] = []
    scanned_total = 0
    for rec in eligible:
        rec_name = rec["record"]
        patient = rec["patient"]
        _, split = group(patient, development)
        fs = int(rec["fs"])
        w = int(round(window_s * fs))
        parts = thirds(int(rec["n"]), k)
        rec_scanned = 0
        for seg in seg_by_rec.get(rec_name, []):
            if seg.get("status") not in ("ok", "partial"):
                continue
            if int(seg.get("n", 0)) < w:
                continue
            rec_scanned += _scan_segment(
                rec,
                seg,
                split,
                c,
                seed,
                quotas,
                chunk_windows,
                qc,
                parts,
                states,
                counts,
            )
        scanned_total += rec_scanned
        per_record.append(
            dict(
                patient=patient,
                record=rec_name,
                split=split,
                fs=fs,
                n=int(rec["n"]),
                windows_scanned=rec_scanned,
            )
        )
    rows: list[dict] = []
    for state in states.values():
        rows.extend(state["items"])
    rows.sort(key=lambda r: (r["record"], r["third"], r["category"], r["start"]))
    summary_rows: list[dict] = []
    for rec in eligible:
        rec_name = rec["record"]
        patient = rec["patient"]
        _, split = group(patient, development)
        for t in range(k):
            for cat in ("clean", "noisy", "uncertain", "unusable"):
                found = counts.get((rec_name, t, cat), 0)
                wanted = quotas.get(cat, 0)
                selected = (
                    len(states.get((rec_name, t, cat), {}).get("items", []))
                    if cat in quotas
                    else 0
                )
                deficit = max(0, wanted - selected) if cat in quotas else 0
                summary_rows.append(
                    dict(
                        patient=patient,
                        record=rec_name,
                        split=split,
                        third=t,
                        category=cat,
                        found=found,
                        wanted=wanted,
                        selected=selected,
                        deficit=deficit,
                    )
                )
    totals = {
        "windows_scanned": scanned_total,
        "selected": len(rows),
        "deficit": sum(r["deficit"] for r in summary_rows),
        "by_category": {
            cat: {
                "found": sum(r["found"] for r in summary_rows if r["category"] == cat),
                "selected": sum(
                    r["selected"] for r in summary_rows if r["category"] == cat
                ),
                "deficit": sum(
                    r["deficit"] for r in summary_rows if r["category"] == cat
                ),
            }
            for cat in ("clean", "noisy", "uncertain", "unusable")
        },
    }
    summary = dict(
        seed=seed,
        window_s=window_s,
        thirds=k,
        quotas=quotas,
        development=development,
        groups=c.get("groups", {}),
        regression_examples=c.get("regression_examples", []),
        records=per_record,
        totals=totals,
        by_record_third_category=summary_rows,
    )
    return rows, summary_rows, summary


def write_windows_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "patient",
        "record",
        "split",
        "third",
        "category",
        "reason",
        "segment",
        "segment_offset",
        "start",
        "stop",
        "absolute_start",
        "absolute_stop",
        "fs",
        "duration_s",
        "seed",
    ]
    for prefix in ("ecg", "ppg"):
        fields.extend(
            f"{prefix}_{key}"
            for key in (
                "category",
                "reason",
                "missing",
                "flat",
                "rail",
                "span",
                "drift",
                "high",
                "similarity",
                "ambiguous",
            )
        )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(summary: dict, summary_rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    csv_path = path.with_suffix(".csv")
    fields = [
        "patient",
        "record",
        "split",
        "third",
        "category",
        "found",
        "wanted",
        "selected",
        "deficit",
    ]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def pilot_timing(
    c: dict,
    *,
    tables: Path | None = None,
    segment_name: str | None = None,
) -> dict:
    records, segments = load_catalog(tables)
    segment_name = segment_name or str(c.get("pilot", "3805787_0212"))
    seg = next(s for s in segments if s["segment"] == segment_name)
    rec = next(r for r in records if r["record"] == seg["record"])
    seed = int(c.get("seed", 20261219))
    sampling = c.get("sampling", {})
    k = int(sampling.get("thirds", 3))
    quotas = {
        "clean": int(sampling.get("clean_per_third", 10)),
        "noisy": int(sampling.get("noisy_per_third", 5)),
    }
    chunk_windows = int(sampling.get("chunk_windows", 20))
    qc = _quality_config(c)
    development = str(c.get("development", "p000107"))
    _, split = group(rec["patient"], development)
    parts = thirds(int(rec["n"]), k)
    states: dict = {}
    counts: dict = {}
    tracemalloc.start()
    t0 = time.perf_counter()
    scanned = _scan_segment(
        rec,
        seg,
        split,
        c,
        seed,
        quotas,
        chunk_windows,
        qc,
        parts,
        states,
        counts,
    )
    elapsed = time.perf_counter() - t0
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    selected = sum(len(s["items"]) for s in states.values())
    return dict(
        record=rec["record"],
        patient=rec["patient"],
        segment=seg["segment"],
        fs=int(seg["fs"]),
        n=int(seg["n"]),
        offset=int(seg["offset"]),
        duration_s=int(seg["n"]) / int(seg["fs"]),
        seed=seed,
        windows_scanned=scanned,
        selected=selected,
        elapsed_s=elapsed,
        ms_per_window=1000 * elapsed / scanned if scanned else None,
        windows_per_s=scanned / elapsed if elapsed > 0 else None,
        peak_rss_mb=rss_mb,
        tracemalloc_peak_mb=peak_traced / (1024 * 1024),
        timestamp=datetime.now(UTC).isoformat(),
    )
