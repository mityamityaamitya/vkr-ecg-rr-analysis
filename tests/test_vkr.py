import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vkr import data
from vkr.data import digital, header, read, restore
from vkr.detection import artificial, detect, intervals
from vkr.evaluation import evaluate, match
from vkr.experiment import windows
from vkr.noise import variants
from vkr.quality import group, quality
from vkr.rejection import scores

C = json.loads(Path("configs/base.json").read_text())


def fixture(p, fmt=16, names=("II", "PLETH")):
    x = np.array([[1, 2], [-128 if fmt == 80 else -32768, 4], [5, 6]])
    p.with_suffix(".hea").write_text(
        f"{p.name} 2 125 3\n"
        + "".join(
            f"{p.name}.dat {fmt} 2(0)/mV 8 0 {x[0, i]} {x[:, i].sum()} 0 {name}\n"
            for i, name in enumerate(names)
        )
    )
    p.with_suffix(".dat").write_bytes(
        (x + 128).astype("u1").tobytes() if fmt == 80 else x.astype("<i2").tobytes()
    )
    return p


@pytest.mark.parametrize("fmt", [16, 80])
def test_integrity(tmp_path, fmt):
    p = fixture(tmp_path / "s", fmt)
    _, n, a = header(p)
    d = p.with_suffix(".dat")
    digital(d, n, a)
    y = read(p, 0, 3, ["PLETH", "II"])
    assert np.isnan(y[1, 1]) and y[1, 0] == 2
    raw = d.read_bytes()
    for index, error in [(0, "initial"), (-1, "checksum")]:
        bad = bytearray(raw)
        bad[index] ^= 1
        d.write_bytes(bad)
        with pytest.raises(ValueError, match=error):
            digital(d, n, a)
    d.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="size"):
        digital(d, n, a)


def test_repair(tmp_path):
    p = fixture(tmp_path / "s")
    d = p.with_suffix(".dat")
    raw = d.read_bytes()
    d.write_bytes(b"old")

    class Response(io.BytesIO):
        headers = {}

    assert "size" in restore(p, "", fetch=lambda *a, **k: Response(b"bad"))
    assert d.read_bytes() == b"old"
    assert restore(p, "", fetch=lambda *a, **k: Response(raw)) == "restored"
    assert next(tmp_path.glob("*.bak")).read_bytes() == b"old"
    assert restore(p, "", fetch=None) == "ok"


def test_duplicate_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "T", tmp_path)
    d = tmp_path / "p00/p01"
    d.mkdir(parents=True)
    for i in [1, 2]:
        fixture(d / f"a{i}")
        fixture(d / f"b{i}", names=("V", "PLETH"))
        (d / f"p01-{i}.hea").write_text(f"p01-{i}/3 2 125 8\na{i} 3\n~ 2\nb{i} 3\n")
    records, segments = data.catalog()
    assert records[1]["duplicate"] == "p01-1"
    assert [s["status"] for s in segments[:3]] == ["partial", "gap", "channels"]
    assert segments[2]["offset"] == 5 and segments[0]["longest"] == 1


def test_inventory(tmp_path):
    dest = tmp_path / "old"
    dest.write_text("safe")
    for root in (tmp_path, tmp_path / "missing"):
        assert subprocess.run(
            [sys.executable, "scripts/inventory.py", root, "-o", dest]
        ).returncode
        assert dest.read_text() == "safe"


@pytest.mark.parametrize("fs", [100, 125])
def test_signal(fs):
    x, ref = artificial(fs, 30)
    assert np.array_equal(detect(x[:, 0], fs, "energy"), ref)
    ix, rr = intervals(ref, x[:, 0], fs)
    assert np.all(rr == 800)
    assert (scores(x, ref, fs, False) > 0.65).all()
    x[ref[1] + 1] = np.nan
    assert 1 not in intervals(ref, x[:, 0], fs)[0]
    assert len(windows(10800 * fs, 30 * fs)) == 360
    assert len(windows(60 * fs - 1, 30 * fs)) == 1
    for z in [np.ones(fs * 30), x[:, 0], np.full(fs * 30, np.nan)]:
        assert quality(z, fs, 0, C)["category"] == "unusable"


def test_noise():
    x = np.repeat(artificial(100, 30)[0], 2, axis=1)
    original = x.copy()
    a = list(variants(x, 100, "s", C))
    b = list(variants(x, 100, "s", C))
    assert len(a) == 37 and np.array_equal(x, original)
    for (y, tag, details), (z, _, _) in zip(a, b):
        np.testing.assert_equal(y, z)
        if tag["target"] == "ecg":
            np.testing.assert_equal(y[:, 1], x[:, 1])
    for k in ["motion", "weak", "breathing", "contact"]:
        det = [d[0] for _, t, d in a if t["kind"] == k and t["target"] == "both"]
        if k == "contact":
            assert det[-1]["fraction"] > det[0]["fraction"]
        else:
            assert det[-1]["snr_db"] < det[0]["snr_db"]


def test_evaluate():
    ref = np.array([0, 100, 200, 300])
    p = np.array([0, 95, 105, 300])
    assert match(ref, p, 10).tolist() == [0, 1, -1, 3]
    ix, rr = intervals(p, np.ones(301), 100)
    before, after, _ = evaluate(ref, p, 100, ix, rr, np.zeros(3), C, True)
    assert before["matched"] == 1 and before["fn"] == before["fp"] == 1
    assert before["wrong"] == 2 / 3 and before["over50"] == 0
    assert after["coverage"] == 0 and after["mae"] == "нет оценки"


def test_split():
    assert group("c05", "p000107") == group("c06", "p000107")
    assert group("p000107", "p000107")[1] != group("p000109", "p000107")[1]


@pytest.mark.skipif(not data.ROOT.exists(), reason="локальный пилот")
def test_pilot():
    p = data.ROOT / "p00/p000107/3805787_0212"
    fs, n, a = header(p)
    assert (fs, n) == (125, 3015875)
    digital(p.with_suffix(".dat"), n, a)
    assert np.isfinite(read(p, 0, n, C["channels"])).all()
    assert len(windows(n, fs * 30)) == 804


def test_qrs_marks(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "wfdb", None)
    np.array([1029, 16 * 1024 + 15, 59 * 1024, 0, 1100, 1025, 0], dtype="<u2").tofile(
        tmp_path / "a.qrs"
    )
    assert data.qrs(tmp_path / "a").tolist() == [5, 1121]


@pytest.mark.parametrize("rate", [100, 125])
def test_full_detectors(rate):
    pytest.importorskip("wfdb")
    pytest.importorskip("neurokit2")
    x, ref = artificial(rate, 30)
    for method in ("xqrs", "neurokit"):
        hits = detect(x[:, 0], rate, method)
        assert np.array_equal(match(ref, hits, 0.1 * rate), np.arange(len(ref)))


@pytest.mark.skipif(not data.ROOT.exists(), reason="требуются локальные записи")
def test_full_data(monkeypatch):
    wfdb = pytest.importorskip("wfdb")
    pytest.importorskip("neurokit2")
    from vkr.detection import nk_quality

    p = data.ROOT / "p00/p000107/3805787_0212"
    a = Path("../data/apnea-ecg/a01")
    hdr = wfdb.rdheader(str(p))
    assert hdr.sig_len == 3015875 and hdr.fs == 125
    x = read(p, 0, 3750, C["channels"])
    ann = data.qrs(a)
    assert len(ann) == 29938
    assert all(0 <= v <= 1 for v in nk_quality(x, 125).values())
    assert set(nk_quality(x, 125)) == {"ecg", "ppg"}
    monkeypatch.setattr(data, "wfdb", None)
    np.testing.assert_allclose(x, read(p, 0, 3750, C["channels"]))
    np.testing.assert_equal(ann, data.qrs(a))


def test_official_size_conflict(tmp_path):
    p = fixture(tmp_path / "s")
    d = p.with_suffix(".dat")
    d.write_bytes(d.read_bytes() + b"extra")
    assert restore(p, "", data.digest(d), fetch=None).startswith(
        "source_conflict: size"
    )
    assert d.read_bytes().endswith(b"extra")


def test_rejection_reason():
    from vkr.rejection import assess, decision

    x, peaks = artificial(125, 30)
    p = peaks[3]
    x[p - 15 : p + 15] *= 0.05
    sc, reasons = assess(x, peaks, 125, False)
    assert decision(2, sc, reasons, 0.65) == "right_amplitude"
    assert decision(3, sc, reasons, 0.65) == "left_amplitude"
    assert decision(4, sc, reasons, 0.65) == "accept"


def test_rejection_tie_prefers_left_peak():
    from vkr.rejection import decision

    sc = np.array([0.5, 0.5, 0.6, 0.4])
    reasons = np.array(["template", "template", "roughness", "amplitude"])
    # Равные баллы: причина отказа относится к левому пику.
    assert decision(0, sc, reasons, 0.65) == "left_template"
    # Меньший балл справа: причина относится к правому пику.
    assert decision(2, sc, reasons, 0.65) == "right_amplitude"


def test_rejection_pulse_delay_penalty():
    from vkr.rejection import assess

    fs = 100
    x, peaks = artificial(fs, 30)
    t = np.arange(len(x))
    ppg = np.zeros(len(x))
    for k, p in enumerate(peaks):
        delay = 0.45 if 5 <= k < 10 else 0.25
        ppg += np.exp(-0.5 * ((t - (p + delay * fs)) / (0.05 * fs)) ** 2)
    x2 = np.column_stack([x[:, 0], ppg])
    base, base_reasons = assess(x2, peaks, fs, False)
    sc, reasons = assess(x2, peaks, fs, True)
    late = np.array([str(r).endswith("+pulse_delay") for r in reasons])
    assert late.tolist() == [5 <= k < 10 for k in range(len(peaks))]
    np.testing.assert_allclose(sc[late], base[late] * 0.85)
    assert all(
        str(r) == f"{b}+pulse_delay" for r, b in zip(reasons[late], base_reasons[late])
    )
    np.testing.assert_allclose(sc[~late], base[~late])
    assert reasons[~late].tolist() == base_reasons[~late].tolist()


def test_rejection_incomplete_and_too_few_beats():
    from vkr.rejection import assess, decision

    fs = 100
    x = np.zeros((1000, 1))
    # Пик 5 ближе 0.12 с к краю, остальных двух мало для шаблона.
    peaks = np.array([5, 200, 500])
    sc, reasons = assess(x, peaks, fs, False)
    assert reasons.tolist() == ["incomplete", "too_few_beats", "too_few_beats"]
    assert (sc == 0).all()
    assert decision(0, sc, reasons, 0.65) == "left_incomplete"
    assert decision(1, sc, reasons, 0.65) == "left_too_few_beats"

    # Комплекс с NaN исключается из шаблона и остаётся incomplete.
    y, peaks_nan = artificial(fs, 30)
    y = y.copy()
    y[peaks_nan[5] + 1, 0] = np.nan
    sc_nan, reasons_nan = assess(y, peaks_nan, fs, False)
    assert reasons_nan[5] == "incomplete"
    assert sc_nan[5] == 0
    assert reasons_nan[4] == "template" and sc_nan[4] > 0


def test_offline_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "T", tmp_path)
    monkeypatch.setattr(data, "TARGETS", ["s"])
    p = fixture(tmp_path / "s")
    d = p.with_suffix(".dat")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/physionet.sha256").write_text(
        "".join(
            f"{data.digest(file)} {file.name}\n" for file in [d, p.with_suffix(".hea")]
        )
    )
    monkeypatch.setattr(
        data, "urlopen", lambda *a, **kw: pytest.fail("unexpected network")
    )
    data.repair()
    assert "s.dat,ok," in (tmp_path / "repair.csv").read_text()
    d.write_bytes(b"corrupt")
    data.repair(tmp_path / "empty")
    assert d.read_bytes() == b"corrupt"
