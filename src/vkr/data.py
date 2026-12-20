"""Проверка локального подмножества WFDB с одним файлом на сегмент."""

import csv
import hashlib
import logging
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

try:
    import wfdb
except ImportError:
    wfdb = None

ROOT = Path("../data/mimic3wdb-matched")
RESULTS = Path("results")
T = RESULTS / "tables"
F = RESULTS / "figures"
SIGNALS = RESULTS / "signals"
URL = "https://physionet.org/files/mimic3wdb-matched/1.0/"


def set_paths(results_dir: Path | str) -> Path:
    """Задать каталог результатов; таблицы, рисунки и сигналы выводятся из него."""
    global RESULTS, T, F, SIGNALS
    RESULTS = Path(results_dir)
    T = RESULTS / "tables"
    F = RESULTS / "figures"
    SIGNALS = RESULTS / "signals"
    return RESULTS


def results_dir() -> Path:
    return T.parent


def tables_dir() -> Path:
    return T


def figures_dir() -> Path:
    return F


def signals_dir() -> Path:
    return T.parent / "signals"


TARGETS = "p00/p000052/3238451_0001 p00/p000052/3238451_0005 p00/p000107/3168852_0001 p00/p000109/3002540_0001 p04/p044083/3314767_0001".split()


def table(name: str, rows: list) -> None:
    if not rows:
        return
    try:
        import pandas as pd
    except ImportError:
        with (T / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    else:
        pd.DataFrame(rows).to_csv(T / name, index=False)


def header(p: Path):
    lines = [
        line.split()
        for line in p.with_suffix(".hea").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    _, k, fs, n, *_ = lines[0]
    a = lines[1:]
    if (
        len(a) != int(k)
        or len({v[1] for v in a}) != 1
        or any(v[0] != p.name + ".dat" for v in a)
    ):
        raise ValueError("channels")
    return int(fs), int(n), a


def digital(path: Path, n: int, a: list) -> np.ndarray:
    """Проверка размера, первого кадра и суммы по модулю 65536."""
    fmt = a[0][1]
    if fmt not in ("16", "80"):
        raise ValueError(fmt)
    size = n * len(a) * (2 if fmt == "16" else 1)
    if not path.exists():
        raise ValueError("missing")
    if path.stat().st_size != size:
        raise ValueError(f"size {path.stat().st_size}/{size}")
    x: np.ndarray = np.memmap(
        path, mode="r", dtype="<i2" if fmt == "16" else "u1", shape=(n, len(a))
    )
    if fmt == "80":
        x = x.astype("i2") - 128
    if not np.array_equal(x[0], [int(v[5]) for v in a]):
        raise ValueError("initial")
    if np.any((x.sum(axis=0) - [int(v[6]) for v in a]) % 65536):
        raise ValueError("checksum")
    return x


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(p: Path, url: str, sha: str = "", fetch=urlopen) -> str:
    """Проверяет временный файл перед заменой, сохраняет старую версию."""
    _, n, a = header(p)
    d = p.with_suffix(".dat")

    def check(q):
        digital(q, n, a)
        if sha and digest(q) != sha:
            raise ValueError("sha256")

    try:
        check(d)
        return "ok"
    except ValueError as exc:
        if sha and d.is_file() and digest(d) == sha:
            return f"source_conflict: {exc}"
    error = ""
    for _ in range(2):
        try:
            with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
                q = Path(tmp.name)
            try:
                with fetch(url, timeout=20) as r, q.open("wb") as out:
                    if "html" in r.headers.get("Content-Type", ""):
                        raise ValueError("HTML")
                    shutil.copyfileobj(r, out)
                check(q)
                if d.exists():
                    shutil.copy2(d, d.with_suffix(".dat." + digest(d) + ".bak"))
                q.replace(d)
                return "restored"
            finally:
                q.unlink(missing_ok=True)
        except (OSError, ValueError) as e:
            error = str(e)
    return error


def repair(directory: Path | None = None):
    wanted = {name + ext for name in TARGETS for ext in (".dat", ".hea")}
    hashes = {}
    saved = Path("configs/physionet.sha256")
    if saved.is_file():
        for entry in saved.read_text().splitlines():
            sha, key = entry.split()
            hashes[key] = sha
    if not wanted <= hashes.keys():
        try:
            manifest = "SHA256SUMS.txt"
            with (
                urlopen(URL + manifest, timeout=15)
                if directory is None
                else (directory / manifest).open("rb")
            ) as f:
                for line in f:
                    parts = line.decode().split()
                    if len(parts) == 2 and re.fullmatch("[0-9a-f]{64}", parts[0]):
                        key = parts[1].removeprefix("./")
                        if key in wanted:
                            hashes[key] = parts[0]
                        if wanted <= hashes.keys():
                            break
        except OSError as e:
            logging.warning("%s", e)
    rows = []
    for t in TARGETS:
        key = t + ".dat"
        source = (
            URL + key
            if directory is None
            else (directory.resolve() / Path(key).name).as_uri()
        )
        h = hashes.get(t + ".hea")
        if h and digest((ROOT / t).with_suffix(".hea")) != h:
            status = "header_sha_mismatch"
        else:
            status = restore(ROOT / t, source, hashes.get(key, ""))
        logging.info("%s %s", key, status)
        d = (ROOT / t).with_suffix(".dat")
        rows.append(
            dict(
                file=key,
                status=status,
                sha=hashes.get(key, ""),
                local_sha=digest(d) if d.exists() else "",
                header_sha=h,
            )
        )
    table("repair.csv", rows)


def runs(mask: np.ndarray):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def catalog(pair=("II", "PLETH")):
    records = []
    segments = []
    seen: dict = {}
    for master in sorted(ROOT.glob("p*/p*/p*-*.hea")):
        if master.stem.endswith("n"):
            continue
        lines = master.read_text().splitlines()
        fs = int(lines[0].split()[2])
        off = total = best = carry = 0
        hashes = []
        rec = master.stem
        base = dict(patient=master.parent.name, record=rec, fs=fs)
        for line in lines[1:]:
            if not line.strip() or line.startswith("#"):
                continue
            sid, length = line.split()[:2]
            n = int(length)
            p = master.parent / sid
            status = "layout" if not n else "gap"
            names = []
            cal = ""
            count = mx = 0
            sha = ""
            if n and sid != "~":
                try:
                    rate, num, a = header(p)
                    if (rate, num) != (fs, n):
                        raise ValueError("header")
                    names = [v[-1] for v in a]
                    cal = "|".join(v[2] for v in a)
                    d = p.with_suffix(".dat")
                    x = digital(d, n, a)
                    sha = digest(d)
                    status = "channels"
                    if set(pair) <= set(names):
                        sentinel = -128 if a[0][1] == "80" else -32768
                        mask = (x[:, names.index(pair[0])] != sentinel) & (
                            x[:, names.index(pair[1])] != sentinel
                        )
                        count = int(mask.sum())
                        total += count
                        status = "ok" if count == n else "partial"
                        spans = runs(mask)
                        if len(spans):
                            mx = int(max(spans[:, 1] - spans[:, 0]))
                            best = max(
                                best, mx, carry + int(spans[0, 1]) if mask[0] else 0
                            )
                            if mask[-1]:
                                carry = (
                                    carry + n if count == n else n - int(spans[-1, 0])
                                )
                        if not mask[-1]:
                            carry = 0
                except (ValueError, OSError) as exc:
                    status = str(exc)
                hashes.append(sha)
            if not count:
                carry = 0
            segments.append(
                dict(
                    **base,
                    segment=sid,
                    path=str(p),
                    offset=off,
                    n=n,
                    status=status,
                    channels="|".join(names),
                    cal=cal,
                    valid=count,
                    longest=mx,
                    sha=sha,
                )
            )
            off += n
        if off != int(lines[0].split()[3]):
            raise ValueError(rec)
        dup = seen.setdefault(tuple(hashes), rec) if hashes and all(hashes) else rec
        records.append(
            dict(
                **base,
                n=off,
                total_h=total / fs / 3600,
                max_h=best / fs / 3600,
                duplicate=dup if dup != rec else "",
                eligible=dup == rec and total >= 3 * 3600 * fs,
            )
        )
    if not records:
        raise ValueError(str(ROOT))
    table("segments.csv", segments)
    table("records.csv", records)
    return records, segments


def read(p: Path, start: int, end: int, channels: list) -> np.ndarray:
    """Физические единицы, пропуски остаются NaN."""
    if wfdb:
        return wfdb.rdrecord(
            str(p), sampfrom=start, sampto=end, channel_names=channels
        ).p_signal
    _, n, a = header(p)
    fmt = a[0][1]
    x = np.memmap(
        p.with_suffix(".dat"),
        mode="r",
        dtype="<i2" if fmt == "16" else "u1",
        shape=(n, len(a)),
    )
    cols = []
    for name in channels:
        i = [v[-1] for v in a].index(name)
        v = a[i]
        g, *b = re.split(r"[()]", v[2].split("/")[0])
        y = x[start:end, i].astype(float)
        y[y == (-32768 if fmt == "16" else 0)] = np.nan
        cols.append(
            (y - (128 if fmt == "80" else 0) - int(b[0] if b else v[4])) / float(g)
        )
    return np.column_stack(cols)


def qrs(p: Path):
    if wfdb:
        ann = wfdb.rdann(str(p), "qrs")
        return ann.sample[np.array(ann.symbol) == "N"]
    words = np.fromfile(p.with_suffix(".qrs"), "<u2")
    peaks = []
    t = i = 0
    while i < len(words) and words[i]:
        code, dt = divmod(int(words[i]), 1024)
        i += 1
        if code == 59:
            t += int(words[i]) * 65536 + int(words[i + 1])
            i += 2
        elif code == 63:
            i += (dt + 1) // 2
        elif code < 59:
            t += dt
            if code == 1:
                peaks.append(t)
    return np.array(peaks)
