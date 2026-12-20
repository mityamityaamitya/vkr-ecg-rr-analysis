import json
from pathlib import Path

import numpy as np
import pytest

from vkr import sampling
from vkr.detection import artificial, detect
from vkr.noise import variants, variants_v2

C = json.loads(Path("configs/base.json").read_text())
C2 = json.loads(Path("configs/v2.json").read_text())


@pytest.fixture(scope="module")
def sample():
    x = np.repeat(artificial(100, 30)[0], 2, axis=1)
    original = x.copy()
    items = list(variants_v2(x, 100, "s", C2))
    return x, original, items


def _by(items, **kwargs):
    out = []
    for y, tag, details in items:
        if all(tag.get(k) == v for k, v in kwargs.items()):
            out.append((y, tag, details))
    return out


def test_determinism_and_no_mutation(sample):
    x, original, items = sample
    np.testing.assert_array_equal(x, original)
    again = list(variants_v2(x, 100, "s", C2))
    assert len(again) == len(items)
    for (y, tag, details), (z, tag2, details2) in zip(items, again):
        assert tag == tag2
        np.testing.assert_equal(y, z)
        assert json.dumps(details, sort_keys=True) == json.dumps(
            details2, sort_keys=True
        )
    other = list(variants_v2(x, 100, "other", C2))
    changed = any(not np.array_equal(a[0], b[0]) for a, b in zip(items[1:], other[1:]))
    assert changed


def test_target_ppg_ecg_identity(sample):
    x, _, items = sample
    ref_peaks = detect(x[:, 0], 100, "energy")
    ppg = _by(items, target="ppg")
    assert ppg
    for y, tag, details in ppg:
        np.testing.assert_array_equal(y[:, 0], x[:, 0])
        assert all(d["channel"] == "ppg" for d in details)
        np.testing.assert_array_equal(detect(y[:, 0], 100, "energy"), ref_peaks)
    for y, tag, details in _by(items, target="ecg"):
        np.testing.assert_array_equal(y[:, 1], x[:, 1])
        assert all(d["channel"] == "ecg" for d in details)
    for y, tag, details in _by(items, target="both"):
        assert {d["channel"] for d in details} == {"ecg", "ppg"}


def test_all_variants_present(sample):
    _, _, items = sample
    assert items[0][1]["kind"] == "control"
    assert items[0][1]["target"] == "none"
    variants_by_kind: dict[str, set[str]] = {}
    for _, tag, _ in items:
        variants_by_kind.setdefault(tag["kind"], set()).add(tag["variant"])
    assert {
        "dropout",
        "flat",
        "near_constant",
        "saturation",
        "step",
        "partial",
    } <= variants_by_kind["contact"]
    assert {
        "center",
        "early",
        "late",
        "high_freq",
        "long_burst",
        "edge",
    } <= variants_by_kind["motion"]
    assert {"base", "fast", "phase"} <= variants_by_kind["breathing"]
    assert {"attenuation", "snr"} <= variants_by_kind["weak"]
    for _, tag, details in items[1:]:
        assert details
        for d in details:
            for key in (
                "start",
                "stop",
                "channel",
                "duration_s",
                "fraction",
                "amplitude",
                "snr_db",
                "variant",
                "params",
            ):
                assert key in d


def test_weak_snr_actual(sample):
    x, _, items = sample
    weak = _by(items, kind="weak", variant="snr", target="ecg")
    assert weak
    for y, tag, details in weak:
        d = details[0]
        target = d["params"]["target_snr_db"]
        assert np.isfinite(d["snr_db"])
        assert abs(d["snr_db"] - target) < 1e-6
        a, b = d["start"], d["stop"]
        z = x[a:b, 0]
        s = z - z.mean()
        useful = d["amplitude"] * s
        noise = y[a:b, 0] - (z.mean() + useful)
        actual = 10 * np.log10(np.mean(useful**2) / np.mean(noise**2))
        assert abs(actual - d["snr_db"]) < 1e-6


def test_additive_snr_on_active_part(sample):
    x, _, items = sample
    for kind in ("motion", "breathing"):
        for y, tag, details in _by(items, kind=kind, target="ecg"):
            d = details[0]
            a, b = d["start"], d["stop"]
            z = x[a:b, 0]
            s = z - z.mean()
            noise = y[a:b, 0] - z
            actual = 10 * np.log10(np.mean(s**2) / np.mean(noise**2))
            assert np.isfinite(d["snr_db"])
            assert abs(actual - d["snr_db"]) < 1e-6
            assert d["duration_s"] == pytest.approx((b - a) / 100)
            assert d["fraction"] == pytest.approx((b - a) / len(x))


def test_contact_variants(sample):
    x, _, items = sample
    n = len(x)
    for y, tag, details in _by(items, kind="contact", target="ecg"):
        d = details[0]
        a, b = d["start"], d["stop"]
        variant = tag["variant"]
        if variant == "dropout":
            assert np.isnan(y[a:b, 0]).all()
            assert d["dropout_duration_s"] == pytest.approx((b - a) / 100)
            assert d["dropout_fraction"] == pytest.approx((b - a) / n)
        elif variant == "flat":
            assert np.isfinite(y[a:b, 0]).all()
            assert np.all(y[a:b, 0] == y[a, 0])
            assert d["amplitude"] == 0
        elif variant == "near_constant":
            assert np.isfinite(y[a:b, 0]).all()
            assert np.std(y[a:b, 0]) < 0.05 * np.std(x[:, 0])
        elif variant == "saturation":
            lo = d["params"]["rail_low"]
            hi = d["params"]["rail_high"]
            assert np.all((y[a:b, 0] >= lo) & (y[a:b, 0] <= hi))
            assert np.any(y[a:b, 0] == lo) or np.any(y[a:b, 0] == hi)
        elif variant == "step":
            diff = y[a:b, 0] - x[a:b, 0]
            assert np.allclose(diff, d["params"]["step_amp"])
        elif variant == "partial":
            assert d["dropout_duration_s"] > 0
            assert d["dropout_fraction"] > 0
            assert d["dropout_fraction"] < d["fraction"]
            assert d["params"]["dropout_intervals"]
            assert np.isfinite(y[a:b, 0]).all()
        assert d["duration_s"] == pytest.approx((b - a) / 100)
        assert d["fraction"] == pytest.approx((b - a) / n)


def test_dropout_duration_and_fraction(sample):
    _, _, items = sample
    for y, tag, details in _by(items, kind="contact", target="ecg"):
        d = details[0]
        if tag["variant"] in ("dropout", "partial"):
            assert d["dropout_duration_s"] > 0
            assert d["dropout_fraction"] > 0
            assert d["dropout_fraction"] <= d["fraction"] + 1e-12
        else:
            assert d["dropout_duration_s"] == 0
            assert d["dropout_fraction"] == 0


def test_edge_and_peak_flags(sample):
    x, _, items = sample
    n = len(x)
    edge_true = edge_false = cross_true = False
    for y, tag, details in items[1:]:
        for d in details:
            a, b = d["start"], d["stop"]
            assert d["edge"] == (a == 0 or b == n)
            assert d["edge_margin_s"] == pytest.approx(min(a, n - b) / 100)
            edge_true |= d["edge"]
            edge_false |= not d["edge"]
            cross_true |= d["crosses_peak"]
    assert edge_true and edge_false and cross_true
    edge_motion = _by(items, kind="motion", variant="edge", target="ecg")
    assert edge_motion and edge_motion[0][2][0]["edge"]
    center_motion = _by(items, kind="motion", variant="center", target="ecg")
    assert center_motion and not center_motion[0][2][0]["edge"]
    breathing = _by(items, kind="breathing", target="ecg")
    assert breathing and breathing[0][2][0]["edge"]
    assert breathing[0][2][0]["crosses_peak"]


def test_old_variants_unchanged():
    x = np.repeat(artificial(100, 30)[0], 2, axis=1)
    original = x.copy()
    items = list(variants(x, 100, "s", C))
    assert len(items) == 37
    np.testing.assert_array_equal(x, original)


def test_sampling_thirds_and_deficit(monkeypatch):
    assert sampling.thirds(10, 3) == [(0, 3), (3, 6), (6, 10)]
    assert sampling.thirds(0, 3) == [(0, 0), (0, 0), (0, 0)]
    fs = 10
    w = 30 * fs
    n = 6 * w
    record = dict(
        patient="p000107",
        record="r1",
        fs=fs,
        n=n,
        total_h=1.0,
        max_h=1.0,
        duplicate="",
        eligible=True,
    )
    segment = dict(
        patient="p000107",
        record="r1",
        fs=fs,
        segment="s1",
        path="unused",
        offset=0,
        n=n,
        status="ok",
        channels="II|PLETH",
        cal="",
        valid=n,
        longest=n,
        sha="",
    )
    full = np.zeros((n, 2))
    for k in range(6):
        full[k * w, 0] = k
    monkeypatch.setattr(sampling.data_mod, "read", lambda p, a, b, ch: full[a:b])

    def fake_quality(win, fs_, ch, qc):
        k = int(win[0])
        cat = "clean" if k % 2 == 0 else "noisy"
        return dict(
            category=cat,
            reason="" if cat == "clean" else "flat",
            missing=0.0,
            flat=0.0,
            rail=0.0,
            span=1.0,
            drift=0.0,
            high=0.0,
            similarity=1.0,
            ambiguous=False,
        )

    monkeypatch.setattr(sampling, "quality", fake_quality)
    c = dict(C2)
    c["sampling"] = dict(C2["sampling"], clean_per_third=2, noisy_per_third=2)
    rows, summary_rows, summary = sampling.sample_windows(c, [record], [segment])
    assert summary["totals"]["windows_scanned"] == 6
    assert summary["totals"]["selected"] == 6
    assert summary["totals"]["deficit"] == 6
    assert all(
        r["deficit"] == 1 for r in summary_rows if r["category"] in ("clean", "noisy")
    )
    rows2, _, _ = sampling.sample_windows(c, [record], [segment])
    assert rows == rows2
    for third in range(3):
        starts = sorted(r["start"] for r in rows if r["third"] == third)
        assert len(starts) == 2
        assert starts[1] - starts[0] >= w
