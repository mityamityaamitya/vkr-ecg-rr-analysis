"""Тесты PPG-логики, выбора порога, заморозки параметров и метрик."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vkr.detection import artificial, intervals
from vkr.evaluation import metric
from vkr.evaluation_v2 import (
    evaluate_rr,
    flatten_metrics,
    metrics_from_counts,
)
from vkr.interval_rejection import assess_intervals, rejection_params
from vkr.ppg import (
    analyze_ppg,
    ppg_interval,
    ppg_quality_ok,
    pulse_assignment_unique,
)
from vkr.rejection import (
    assess_intervals_for_mode,
    assess_mode,
    resolve_rejection_mode,
)

ROOT = Path(__file__).resolve().parents[1]
C2 = json.loads((ROOT / "configs/v2.json").read_text())


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_ecg(fs: int, seconds: int, peaks: np.ndarray) -> np.ndarray:
    t = np.arange(fs * seconds)
    y = 0.02 * np.sin(t / fs * 2)
    for p in peaks:
        y += np.exp(-0.5 * ((t - p) / (0.022 * fs)) ** 2)
        y += 0.18 * np.exp(-0.5 * ((t - p - 0.24 * fs) / (0.05 * fs)) ** 2)
    return y[:, None]


def _make_ppg(
    fs: int,
    n: int,
    peaks: np.ndarray,
    delays_s: np.ndarray | float = 0.25,
    sign: float = 1.0,
) -> np.ndarray:
    t = np.arange(n)
    y = np.zeros(n)
    delays = np.broadcast_to(np.asarray(delays_s, dtype=float), (len(peaks),))
    for p, delay in zip(peaks, delays):
        y += sign * np.exp(-0.5 * ((t - (p + delay * fs)) / (0.05 * fs)) ** 2)
    return y


def test_ppg_delay_by_reliable_neighbors():
    fs = 100
    peaks = np.arange(100, 2500, 80)
    delays = np.where(np.arange(len(peaks)) < 15, 0.22, 0.28)
    x = _make_ecg(fs, 30, peaks)
    ppg = _make_ppg(fs, len(x), peaks, delays)
    x2 = np.column_stack([x[:, 0], ppg])
    p = rejection_params(C2)
    info = analyze_ppg(x2, peaks, fs, p, True)
    assert info["available"] is True
    assert info["assigned_fraction"] == pytest.approx(1.0)
    assert info["delay_consistency"] == pytest.approx(1.0)
    assert info["median_delay"] == pytest.approx(0.25, abs=0.01)
    # Задержка для интервала берётся по надёжным соседним ударам, а не только
    # по глобальной медиане: во второй половине она около 0.28.
    valid_set = set(range(len(peaks) - 1))
    hard_signal = {k: False for k in valid_set}
    available, consistent, expected, missed = ppg_interval(
        peaks, 20, fs, p, info, hard_signal, valid_set, 0, len(peaks) - 2
    )
    assert available is True
    assert consistent is True
    assert expected == pytest.approx(0.28, abs=0.01)
    assert missed is False


def test_ppg_no_pulse_reuse_and_local_fallback():
    fs = 100
    peaks = np.arange(100, 2500, 80)
    x = _make_ecg(fs, 30, peaks)
    ppg = _make_ppg(fs, len(x), peaks, 0.25)
    # Убираем импульс одного удара: он не должен быть повторно использован.
    missing_peak = int(peaks[10])
    pulse_pos = int(round(missing_peak + 0.25 * fs))
    ppg[pulse_pos - 15 : pulse_pos + 16] = 0.0
    x2 = np.column_stack([x[:, 0], ppg])
    p = rejection_params(C2)
    info = analyze_ppg(x2, peaks, fs, p, True)
    assigned = info["assigned"]
    used = assigned[assigned >= 0]
    assert len(used) == len(set(used.tolist()))
    assert info["available"] is True
    assert info["assigned_fraction"] < 1.0
    # Для интервала с концом в пропущенном ударе нет свободного импульса —
    # возврат к режиму ЭКГ без штрафа.
    valid_set = set(range(len(peaks) - 1))
    available, consistent, _, _ = ppg_interval(
        peaks, 9, fs, p, info, {}, valid_set, 0, len(peaks) - 2
    )
    assert available is False
    assert consistent is None

    # Два близких пика претендуют на один импульс: назначение 1:1.
    close_peaks = np.array([100, 150, 230, 310, 390, 470, 550, 630])
    close_ppg = _make_ppg(fs, 800, close_peaks, 0.25)
    # Убираем импульс второго пика: на его место претендует импульс первого.
    close_ppg[int(round(150 + 0.25 * fs)) - 15 : int(round(150 + 0.25 * fs)) + 16] = 0.0
    close_x = _make_ecg(fs, 8, close_peaks)
    close_x2 = np.column_stack([close_x[:, 0], close_ppg])
    close_info = analyze_ppg(close_x2, close_peaks, fs, p, True)
    close_assigned = close_info["assigned"]
    close_used = close_assigned[close_assigned >= 0]
    assert len(close_used) == len(set(close_used.tolist()))
    assert int((close_assigned >= 0).sum()) < len(close_peaks)
    close_valid = set(range(len(close_peaks) - 1))
    close_available, _, _, _ = ppg_interval(
        close_peaks, 0, fs, p, close_info, {}, close_valid, 0, len(close_peaks) - 2
    )
    assert close_available is False


def test_ppg_fallback_bad_or_missing():
    fs = 100
    x, truth = artificial(fs, 30)
    p = rejection_params(C2)
    # Нет канала PPG.
    info = analyze_ppg(x, truth, fs, p, True)
    assert info["available"] is False
    # ppg_ok=False.
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    x2 = np.column_stack([x[:, 0], ppg])
    info_off = analyze_ppg(x2, truth, fs, p, False)
    assert info_off["available"] is False
    # Плоская PPG.
    flat = np.column_stack([x[:, 0], np.ones(len(x))])
    assert analyze_ppg(flat, truth, fs, p, True)["available"] is False
    # Пропуски в PPG.
    missing = np.column_stack([x[:, 0], np.full(len(x), np.nan)])
    assert analyze_ppg(missing, truth, fs, p, True)["available"] is False
    # Случайный шум: глобальная надёжность не проходит.
    rng = np.random.default_rng(0)
    noisy = np.column_stack([x[:, 0], rng.normal(0, 1, len(x))])
    assert analyze_ppg(noisy, truth, fs, p, True)["available"] is False
    # Решения при плохой PPG совпадают с режимом ЭКГ и не получают штрафа.
    ecg = assess_intervals(x2, truth, fs, C2, ppg_ok=False)
    bad = assess_intervals(noisy, truth, fs, C2, ppg_ok=True)
    assert all(not r.ppg_available for r in bad)
    assert all(r.features.ppg_consistent is None for r in bad)
    assert [r.decision.label for r in bad] == [r.decision.label for r in ecg]
    assert all("ppg_inconsistent" not in r.decision.reasons for r in bad)


def test_ppg_polarity_auto_detection():
    fs = 100
    peaks = np.arange(100, 2500, 80)
    x = _make_ecg(fs, 30, peaks)
    ppg = _make_ppg(fs, len(x), peaks, 0.25, sign=-1.0)
    x2 = np.column_stack([x[:, 0], ppg])
    p = rejection_params(C2)
    info = analyze_ppg(x2, peaks, fs, p, True)
    assert info["available"] is True
    assert info["sign"] == -1
    assert info["median_delay"] == pytest.approx(0.25, abs=0.01)


def test_v2_ecg_vs_v2_ppg_decision_changes():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    x2 = np.column_stack([x[:, 0], ppg])
    # Сдвиг задержки на части ударов: v2_ecg принимает, v2_ppg отправляет в review.
    shifted = np.zeros(len(x))
    for k, peak in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        shifted += np.exp(
            -0.5 * ((np.arange(len(x)) - (peak + delay * fs)) / (0.05 * fs)) ** 2
        )
    x3 = np.column_stack([x[:, 0], shifted])
    ecg = assess_intervals(x3, truth, fs, C2, ppg_ok=False)
    ppg_res = assess_intervals(x3, truth, fs, C2, ppg_ok=True)
    changed = [
        (a, b) for a, b in zip(ecg, ppg_res) if a.decision.label != b.decision.label
    ]
    assert changed
    for a, b in changed:
        assert a.decision.label == "accept"
        assert b.decision.label == "review"
        assert "ppg_inconsistent" in b.decision.reasons
        assert b.ppg_available is True
        assert b.features.ppg_consistent is False
    # Пропущенный пик: PPG отмечает непринятый импульс внутри интервала.
    proposals = np.delete(truth, 10)
    missed = assess_intervals(x2, proposals, fs, C2, ppg_ok=True)
    assert missed[9].features.extra["ppg_missed_pulse"] is True
    assert missed[9].decision.label == "reject"


def test_no_rejection_mode_keeps_all_intervals():
    ref = np.array([0, 100, 200, 300])
    pred = ref.copy()
    ix, rr = intervals(pred, np.ones(301), 100)
    stages = {
        "no_rejection": {
            "keep": np.ones(len(ix), dtype=bool),
            "review": np.zeros(len(ix), dtype=bool),
        }
    }
    result = evaluate_rr(ref, pred, 100, ix, rr, stages, complete=True)
    counts = result["stages"]["no_rejection"]["counts"]
    metrics = result["stages"]["no_rejection"]["metrics"]
    assert counts["issued"] == counts["proposed"] == 3
    assert counts["review"] == 0
    assert metrics["review_share"]["value"] == 0.0
    assert metrics["coverage"]["value"] == 1.0
    assert metrics["wrong"]["value"] == 0.0


def test_threshold_selection_criterion():
    select = _load_script("select_threshold.py")
    items = [
        {
            "mode": "v2",
            "threshold": 0.5,
            "errors": 10,
            "combined": {"metrics": {"coverage": {"value": 0.90}}},
        },
        {
            "mode": "v2",
            "threshold": 0.65,
            "errors": 8,
            "combined": {"metrics": {"coverage": {"value": 0.88}}},
        },
        {
            "mode": "v2",
            "threshold": 0.75,
            "errors": 8,
            "combined": {"metrics": {"coverage": {"value": 0.86}}},
        },
        {
            "mode": "v2",
            "threshold": 0.85,
            "errors": 5,
            "combined": {"metrics": {"coverage": {"value": 0.80}}},
        },
        {
            "mode": "no_rejection",
            "threshold": None,
            "errors": 100,
            "combined": {"metrics": {"coverage": {"value": 0.99}}},
        },
    ]
    selected, met = select._select(items, 0.85)
    assert met is True
    assert selected is not None
    # Минимум ошибок при покрытии >= 0.85; при равенстве — большее покрытие.
    assert selected["threshold"] == 0.65
    selected_none, met_none = select._select(items, 0.95)
    assert met_none is False
    assert selected_none is None


def test_archive_threshold_accepts_relative_paths(tmp_path, monkeypatch):
    select = _load_script("select_threshold.py")
    monkeypatch.chdir(tmp_path)
    config = Path("trial.json")
    criterion = Path("criterion.json")
    config.write_text(json.dumps(C2))
    criterion.write_text(json.dumps({"grid": [0.75], "min_coverage": 0.85}))
    select.run(config, Path("tables"), Path("docs"), criterion)
    frozen = json.loads(Path("tables/frozen_params.json").read_text())
    assert (ROOT / frozen["config"]).resolve() == config.resolve()
    assert (ROOT / frozen["criterion"]).resolve() == criterion.resolve()
    assert frozen["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()


def test_frozen_params_and_criterion_files():
    folder = ROOT / "results/v2/20261219-v2/ppg"
    if not folder.exists():
        folder = ROOT / "docs/results/v2/20261219-v2/ppg"
    criterion_path = folder / "threshold_criterion.json"
    frozen_path = folder / "frozen_params.json"
    assert criterion_path.exists()
    assert frozen_path.exists()
    criterion = json.loads(criterion_path.read_text())
    for key in ("timestamp", "formulation", "min_coverage", "why_min_coverage", "grid"):
        assert key in criterion
    assert 0.65 in criterion["grid"]
    assert 0.85 in criterion["grid"]
    assert criterion["include_no_rejection"] is True
    frozen = json.loads(frozen_path.read_text())
    for key in (
        "config",
        "config_sha256",
        "threshold",
        "criterion",
        "git_head",
        "timestamp",
    ):
        assert key in frozen
    config_path = ROOT / frozen["config"]
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert digest == frozen["config_sha256"]
    config = json.loads(config_path.read_text())
    assert config["rejection_v2"]["accept_threshold"] == frozen["threshold"]
    assert frozen["threshold"] in criterion["grid"]


def test_metrics_no_estimate():
    empty = metric(0, 0)
    assert empty["value"] is None
    assert empty["status"] == "нет оценки"
    counts = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "proposed": 0,
        "issued": 0,
        "matched": 0,
        "reference": 0,
        "absolute_ms": 0.0,
        "bad": 0,
        "unmatched_accepted": 0,
        "review": 0,
        "complete": True,
    }
    metrics = metrics_from_counts(counts)
    for name in (
        "se",
        "ppv",
        "f1",
        "coverage",
        "mae",
        "over50",
        "wrong",
        "review_share",
    ):
        assert metrics[name]["value"] is None
        assert metrics[name]["status"] == "нет оценки"
    flat = flatten_metrics(metrics)
    assert flat["coverage"] == "нет оценки"
    assert flat["coverage_num"] == 0
    assert flat["coverage_den"] == 0


def test_resolve_rejection_mode_and_aliases():
    assert resolve_rejection_mode("v2") == "v2_auto"
    assert resolve_rejection_mode("v2_auto") == "v2_auto"
    assert resolve_rejection_mode("v2_ecg") == "v2_ecg"
    assert resolve_rejection_mode("v2_ppg") == "v2_ppg"
    assert resolve_rejection_mode("legacy") == "legacy"
    assert resolve_rejection_mode("no_rejection") == "no_rejection"
    with pytest.raises(ValueError):
        resolve_rejection_mode("unknown")


def test_ppg_quality_ok_and_requested():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    x2 = np.column_stack([x[:, 0], ppg])
    assert ppg_quality_ok(x2, fs, C2) is True
    assert ppg_quality_ok(x, fs, C2) is False
    assert ppg_quality_ok(np.column_stack([x[:, 0], np.ones(len(x))]), fs, C2) is False
    assert (
        ppg_quality_ok(np.column_stack([x[:, 0], np.full(len(x), np.nan)]), fs, C2)
        is False
    )
    p = rejection_params(C2)
    not_requested = analyze_ppg(x2, truth, fs, p, True, requested=False)
    assert not_requested["requested"] is False
    assert not_requested["available"] is False
    assert not_requested["reason"] == "not_requested"
    bad_quality = analyze_ppg(x2, truth, fs, p, False, requested=True)
    assert bad_quality["requested"] is True
    assert bad_quality["available"] is False
    assert bad_quality["reason"] == "ppg_ok_false"
    good = analyze_ppg(x2, truth, fs, p, True, requested=True)
    assert good["requested"] is True
    assert good["available"] is True
    assert pulse_assignment_unique(good)
    assigned = good["assigned"]
    used = assigned[assigned >= 0]
    assert len(used) == len(set(used.tolist()))


def test_v2_ecg_independent_of_ppg():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    good = np.column_stack([x[:, 0], ppg])
    bad = np.column_stack([x[:, 0], np.ones(len(x))])
    shifted = np.zeros(len(x))
    for k, peak in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        shifted += np.exp(
            -0.5 * ((np.arange(len(x)) - (peak + delay * fs)) / (0.05 * fs)) ** 2
        )
    inconsistent = np.column_stack([x[:, 0], shifted])
    base = assess_intervals_for_mode(x, truth, fs, "v2_ecg", C2)
    for data in (good, bad, inconsistent):
        res = assess_intervals_for_mode(data, truth, fs, "v2_ecg", C2)
        assert [r.decision for r in res] == [r.decision for r in base]
        assert [r.features for r in res] == [r.features for r in base]
        assert all(not r.ppg_requested for r in res)
        assert all(not r.ppg_available for r in res)
        assert all(not r.ppg_influenced for r in res)
        assert all(not r.decision.ppg_requested for r in res)
        assert all(not r.features.ppg_requested for r in res)


def test_v2_ppg_uses_ppg_and_falls_back_to_ecg():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    good = np.column_stack([x[:, 0], ppg])
    shifted = np.zeros(len(x))
    for k, peak in enumerate(truth):
        delay = 0.45 if 5 <= k < 10 else 0.25
        shifted += np.exp(
            -0.5 * ((np.arange(len(x)) - (peak + delay * fs)) / (0.05 * fs)) ** 2
        )
    inconsistent = np.column_stack([x[:, 0], shifted])
    ecg = assess_intervals_for_mode(inconsistent, truth, fs, "v2_ecg", C2)
    ppg_res = assess_intervals_for_mode(inconsistent, truth, fs, "v2_ppg", C2)
    changed = [
        (a, b) for a, b in zip(ecg, ppg_res) if a.decision.label != b.decision.label
    ]
    assert changed
    for a, b in changed:
        assert a.decision.label == "accept"
        assert b.decision.label == "review"
        assert "ppg_inconsistent" in b.decision.reasons
        assert b.ppg_requested is True
        assert b.ppg_available is True
        assert b.ppg_influenced is True
        assert b.decision.ppg_influenced is True
        assert b.features.ppg_influenced is True

    # Хорошая PPG: запрошена и доступна, но решения совпадают с ЭКГ.
    good_ppg = assess_intervals_for_mode(good, truth, fs, "v2_ppg", C2)
    good_ecg = assess_intervals_for_mode(good, truth, fs, "v2_ecg", C2)
    assert all(r.ppg_requested for r in good_ppg)
    assert all(r.ppg_available for r in good_ppg)
    assert all(not r.ppg_influenced for r in good_ppg)
    assert [r.decision.label for r in good_ppg] == [r.decision.label for r in good_ecg]

    # Плохая/отсутствующая PPG: запрошена, но решение возвращается к ЭКГ.
    for data in (
        np.column_stack([x[:, 0], np.ones(len(x))]),
        np.column_stack([x[:, 0], np.full(len(x), np.nan)]),
        x,
    ):
        fallback = assess_intervals_for_mode(data, truth, fs, "v2_ppg", C2)
        ecg_only = assess_intervals_for_mode(data, truth, fs, "v2_ecg", C2)
        assert all(r.ppg_requested for r in fallback)
        assert all(not r.ppg_available for r in fallback)
        assert all(not r.ppg_influenced for r in fallback)
        assert [
            (r.decision.label, r.decision.reasons, r.decision.score) for r in fallback
        ] == [
            (r.decision.label, r.decision.reasons, r.decision.score) for r in ecg_only
        ]
        assert all("ppg_inconsistent" not in r.decision.reasons for r in fallback)


def test_v2_auto_alias_and_no_rejection_mode():
    fs = 100
    x, truth = artificial(fs, 30)
    ppg = _make_ppg(fs, len(x), truth, 0.25)
    x2 = np.column_stack([x[:, 0], ppg])
    auto_on = assess_intervals_for_mode(x2, truth, fs, "v2", C2, ppg_ok=True)
    ppg_on = assess_intervals_for_mode(x2, truth, fs, "v2_ppg", C2, ppg_ok=True)
    assert [r.decision for r in auto_on] == [r.decision for r in ppg_on]
    assert all(r.ppg_requested for r in auto_on)
    auto_off = assess_intervals_for_mode(x2, truth, fs, "v2_auto", C2, ppg_ok=False)
    ecg = assess_intervals_for_mode(x2, truth, fs, "v2_ecg", C2)
    assert [r.decision for r in auto_off] == [r.decision for r in ecg]
    assert all(not r.ppg_requested for r in auto_off)

    no_rej = assess_intervals_for_mode(x, truth, fs, "no_rejection", C2)
    assert len(no_rej) == len(truth) - 1
    assert all(r.decision.label == "accept" for r in no_rej)
    assert all(r.decision.score is None for r in no_rej)
    assert all(r.version == "no_rejection" for r in no_rej)
    assert all(r.decision.reasons == ("no_rejection",) for r in no_rej)

    sc, reasons = assess_mode(x, truth, fs, False, "legacy")
    assert len(sc) == len(truth) and len(reasons) == len(truth)
    via_mode = assess_mode(x, truth, fs, False, "v2_ecg", C2)
    assert [r.decision for r in via_mode] == [r.decision for r in ecg]


def test_internal_candidate_cannot_reuse_assigned_or_unavailable_pulse():
    from vkr.interval_rejection import _internal_candidates

    fs = 100
    z = np.zeros(200)
    z[80] = 8.0
    info = {"available": True, "used": set(), "pulses": np.array([105])}

    def supported(delay):
        candidates = _internal_candidates(
            z[:, None],
            0,
            170,
            fs,
            rejection_params(C2),
            z,
            None,
            None,
            info,
            delay,
            1.0,
        )
        return any(item["ppg"] for item in candidates)

    assert supported(0.25)
    assert not supported(None)
    info["used"].add(105)
    assert not supported(0.25)
