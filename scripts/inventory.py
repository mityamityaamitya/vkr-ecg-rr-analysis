#!/usr/bin/env python3
"""Инвентаризация скачанных баз PhysioNet (Apnea-ECG и MIMIC-III WDB Matched Subset).

Читает только текстовые WFDB-заголовки (.hea), без wfdb/numpy.
Выводит CSV в stdout и сводку в stderr.

Запуск:
    python3 scripts/inventory.py ../data -o docs/inventory.csv
"""

from __future__ import annotations

import argparse
import tempfile
import csv
import glob
import sys
from pathlib import Path

ECG_NAMES = {"ECG", "I", "II", "III", "AVR", "AVL", "AVF", "V", "MCL", "V1", "V5"}
PPG_NAMES = {"PLETH", "PPG"}


def parse_header(path: Path) -> dict:
    """Разбирает WFDB-заголовок: первая строка + список сигналов."""
    lines = path.read_text(errors="ignore").splitlines()
    if not lines:
        return {}
    first = lines[0].split()
    nseg = int(first[0].split("/")[1]) if "/" in first[0] else 1
    nsig = int(first[1])
    fs = float(first[2])
    nsamp = int(first[3]) if len(first) > 3 and first[3].isdigit() else 0
    sigs = []
    for line in lines[1:]:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if parts[0] == "~":
            # строка сигнала layout-заголовка: ... II
            if len(parts) >= 9:
                sigs.append(parts[-1])
        elif len(parts) >= 9:
            # обычная строка сигнала: filename fmt gain ... name
            sigs.append(parts[-1])
    return {"nseg": nseg, "nsig": nsig, "fs": fs, "nsamp": nsamp, "sigs": sigs}


def inventory_apnea(data: Path) -> list[dict]:
    rows = []
    for hea in sorted(glob.glob(str(data / "apnea-ecg" / "*.hea"))):
        p = Path(hea)
        name = p.stem
        if name.endswith("er") or name.endswith("r"):
            continue
        h = parse_header(p)
        if not h:
            continue
        dur_h = h["nsamp"] / h["fs"] / 3600 if h["fs"] else 0
        extra = (data / "apnea-ecg" / f"{name}r.hea").exists()
        rows.append(
            {
                "db": "apnea-ecg",
                "record": name,
                "duration_h": round(dur_h, 2),
                "fs_hz": h["fs"],
                "n_segments": h["nseg"],
                "signals": "|".join(h["sigs"]),
                "has_ecg": any(s in ECG_NAMES for s in h["sigs"]),
                "has_ppg": any(s in PPG_NAMES for s in h["sigs"]),
                "has_resp_spo2": extra,
                "has_apn_ann": (data / "apnea-ecg" / f"{name}.apn").exists(),
                "has_qrs_ann": (data / "apnea-ecg" / f"{name}.qrs").exists(),
            }
        )
    return rows


def inventory_mimic(data: Path) -> list[dict]:
    rows = []
    root = data / "mimic3wdb-matched"
    for hea in sorted(glob.glob(str(root / "p*" / "p*" / "*.hea"))):
        p = Path(hea)
        name = p.stem
        if name.endswith("n") or "_layout" in name or "_" in name:
            continue
        h = parse_header(p)
        if not h:
            continue
        dur_h = h["nsamp"] / h["fs"] / 3600 if h["fs"] else 0
        lines = p.read_text(errors="ignore").splitlines()
        layout = lines[1].split()[0] if len(lines) > 1 else None
        sigs = []
        if layout:
            lp = p.parent / f"{layout}.hea"
            if lp.exists():
                sigs = parse_header(lp)["sigs"]
        # сегменты перечислены в master-заголовке, начиная с 3-й строки
        seg_names = [
            ln.split()[0] for ln in lines[2:] if ln.strip() and not ln.startswith("#")
        ]
        seg_with_both = 0
        seg_total = 0
        for sn in seg_names:
            sf = p.parent / f"{sn}.hea"
            if not sf.exists():
                continue
            sh = parse_header(sf)
            if not sh:
                continue
            seg_total += 1
            if any(s in ECG_NAMES for s in sh["sigs"]) and any(
                s in PPG_NAMES for s in sh["sigs"]
            ):
                seg_with_both += 1
        rows.append(
            {
                "db": "mimic3wdb-matched",
                "record": f"{p.parent.name}/{name}",
                "duration_h": round(dur_h, 2),
                "fs_hz": h["fs"],
                "n_segments": h["nseg"],
                "signals": "|".join(sigs),
                "has_ecg": any(s in ECG_NAMES for s in sigs),
                "has_ppg": any(s in PPG_NAMES for s in sigs),
                "has_resp_spo2": False,
                "has_apn_ann": False,
                "has_qrs_ann": False,
                "segments_with_ecg_and_ppg": seg_with_both,
                "segments_total": seg_total,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", type=Path, default=Path("../data"))
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    rows = inventory_apnea(data) + inventory_mimic(data)
    if not rows:
        parser.error(f"Нет записей в {data}")
    fields = [
        "db",
        "record",
        "duration_h",
        "fs_hz",
        "n_segments",
        "signals",
        "has_ecg",
        "has_ppg",
        "has_resp_spo2",
        "has_apn_ann",
        "has_qrs_ann",
        "segments_with_ecg_and_ppg",
        "segments_total",
    ]

    def write(stream):
        w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if args.o:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=args.o.parent, delete=False, newline=""
        ) as out:
            write(out)
        Path(out.name).replace(args.o)
    else:
        write(sys.stdout)
    print(f"records: {len(rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
