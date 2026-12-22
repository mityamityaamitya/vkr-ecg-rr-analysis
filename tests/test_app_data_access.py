"""Проверки вычислительного ядра приложения без Streamlit."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from app import data_access  # noqa: E402
from vkr import rejection  # noqa: E402
from vkr.evaluation_v2 import metrics_from_counts  # noqa: E402
from vkr.interval_rejection import rejection_params  # noqa: E402
from vkr.review import Label, evaluate_review  # noqa: E402


def _load_review_evaluate_module():
    path = CODE_ROOT / "scripts" / "review_evaluate.py"
    spec = importlib.util.spec_from_file_location("review_evaluate_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _example_state(group_id: str):
    config = data_access.working_config()
    spec = data_access.find_record(group_id)
    assert spec is not None
    state = data_access.compute_signal_state(
        spec,
        start_s=spec.default_start_s,
        end_s=spec.default_end_s,
        detector=data_access.default_detector(config),
        mode="v2_ecg",
        threshold=data_access.default_threshold(config, "v2_ecg"),
        config=config,
        use_passed_peaks=True,
    )
    return config, spec, state


def test_examples_match_direct_algorithm_and_cli():
    review_evaluate = _load_review_evaluate_module()
    config, _, state = _example_state("synthetic:deleted_peak")
    record = next(r for r in state.visible_records if abs(r.duration_s - 1.6) < 0.05)
    assert record.label == "reject"
    assert record.score == 0.0
    assert "near_double_rr" in record.reasons
    assert "internal_candidate" in record.reasons

    direct = rejection.assess_intervals_for_mode(
        state.y,
        state.peaks,
        state.fs,
        "v2_ecg",
        config,
        ppg_ok=False,
        other_peaks=state.other_peaks,
    )
    item = next(
        entry
        for entry in direct
        if entry.start == record.start and entry.end == record.end
    )
    assert item.decision.label == record.label
    assert item.decision.score == record.score
    assert tuple(item.decision.reasons) == record.reasons

    cli_labels = review_evaluate._decisions_for_peaks(
        state.y,
        state.peaks,
        state.fs,
        "v2_ecg",
        config,
        rejection_params(config),
        data_access.default_threshold(config, "v2_ecg"),
        state.other_peaks,
    )
    assert cli_labels == tuple(r.label for r in state.records)

    _, _, state2 = _example_state("synthetic:three_pulses")
    record2 = state2.visible_records[0]
    assert record2.label == "review"
    assert record2.score is None
    assert "insufficient_context" in record2.reasons
    direct2 = rejection.assess_intervals_for_mode(
        state2.y,
        state2.peaks,
        state2.fs,
        "v2_ecg",
        config,
        ppg_ok=False,
        other_peaks=state2.other_peaks,
    )
    item2 = next(
        entry
        for entry in direct2
        if entry.start == record2.start and entry.end == record2.end
    )
    assert item2.decision.label == "review"
    assert item2.decision.score is None
    assert tuple(item2.decision.reasons) == record2.reasons


def test_threshold_change_keeps_peaks_and_noise_and_recomputes_decisions():
    spec = data_access.find_record("apnea:x02")
    if spec is None:
        pytest.skip("нет локальной записи x02")
    config = data_access.working_config()
    data_access.clear_caches()
    kwargs = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        noise_kind="motion",
        noise_variant="center",
        noise_channel="ecg",
        noise_level=0.55,
        seed=7,
        config=config,
    )
    state_low = data_access.compute_signal_state(spec, threshold=0.4, **kwargs)
    stats_low = data_access.cache_stats()
    state_high = data_access.compute_signal_state(spec, threshold=0.6, **kwargs)
    stats_high = data_access.cache_stats()

    assert np.array_equal(state_low.peaks, state_high.peaks)
    assert np.array_equal(state_low.y, state_high.y)
    assert state_low.details == state_high.details
    assert state_low.noise_key == state_high.noise_key
    assert stats_high["noise_hit"] > stats_low["noise_hit"]
    assert stats_high["detect_hit"] > stats_low["detect_hit"]
    assert stats_high["feature_hit"] > stats_low["feature_hit"]
    labels_low = [r.label for r in state_low.visible_records]
    labels_high = [r.label for r in state_high.visible_records]
    assert labels_low != labels_high
    assert "accept" in labels_low and "review" in labels_high


def test_noise_seed_reproducibility():
    spec = data_access.find_record("synthetic:regular")
    assert spec is not None
    config = data_access.working_config()
    kwargs = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        noise_kind="motion",
        noise_variant="center",
        noise_channel="ecg",
        noise_level=0.55,
        config=config,
    )
    state_a = data_access.compute_signal_state(spec, seed=123, **kwargs)
    state_b = data_access.compute_signal_state(spec, seed=123, **kwargs)
    state_c = data_access.compute_signal_state(spec, seed=124, **kwargs)
    assert np.array_equal(state_a.y, state_b.y)
    assert np.array_equal(state_a.peaks, state_b.peaks)
    assert state_a.counts == state_b.counts
    assert not np.array_equal(state_a.y, state_c.y)

    x = state_a.x
    y1, details1, _ = data_access.apply_noise(
        x, spec.fs, "seed-test", "motion", "center", "ecg", 0.55, 123, config
    )
    y2, details2, _ = data_access.apply_noise(
        x, spec.fs, "seed-test", "motion", "center", "ecg", 0.55, 123, config
    )
    y3, _, _ = data_access.apply_noise(
        x, spec.fs, "seed-test", "motion", "center", "ecg", 0.55, 124, config
    )
    assert np.array_equal(y1, y2)
    assert details1 == details2
    assert not np.array_equal(y1, y3)


def test_no_ppg_handling():
    spec = data_access.find_record("synthetic:regular")
    assert spec is not None
    config = data_access.working_config()
    base = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        noise_kind="contact",
        noise_variant="dropout",
        noise_level=0.55,
        seed=1,
        config=config,
    )
    state_ppg = data_access.compute_signal_state(spec, noise_channel="ppg", **base)
    assert any("PPG отсутствует" in message for message in state_ppg.messages)
    assert np.array_equal(state_ppg.x, state_ppg.y)

    state_both = data_access.compute_signal_state(spec, noise_channel="both", **base)
    assert any("только к каналу ЭКГ" in message for message in state_both.messages)
    assert not np.array_equal(state_both.x, state_both.y)


def test_signal_problem_handling(monkeypatch):
    spec = data_access.find_record("synthetic:regular")
    assert spec is not None
    config = data_access.working_config()
    base = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
    )
    cases = [
        (np.zeros((0, 1)), "пустой участок"),
        (np.zeros((10, 1)), "Слишком короткий участок"),
        (np.zeros((300, 1)), "Плоская линия"),
        (np.full((300, 1), np.nan), "все отсчёты NaN"),
    ]
    for array, expected in cases:
        monkeypatch.setattr(
            data_access, "load_signal_slice", lambda *args, _a=array, **kwargs: _a
        )
        state = data_access.compute_signal_state(spec, **base)
        assert any(expected in message for message in state.messages)
        assert state.visible_records == []
        assert state.counts["proposed"] == 0

    with pytest.raises(ValueError, match="конец должен быть больше начала"):
        data_access.compute_signal_state(spec, **{**base, "start_s": 10, "end_s": 5})


def test_missing_files_and_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(data_access, "BLIND_DIR", tmp_path / "missing-blind")
    with pytest.raises(ValueError, match="Слепой набор не найден"):
        data_access.load_blind_windows()
    with pytest.raises(ValueError, match="Слепой набор не найден"):
        data_access.load_blind_signals()

    monkeypatch.setattr(
        data_access, "FROZEN_CONFIG_PATH", tmp_path / "missing-frozen.json"
    )
    monkeypatch.setattr(data_access, "NEXT_CONFIG_PATH", tmp_path / "missing-next.json")
    status = data_access.frozen_config_status()
    assert status["ok"] is False
    assert status["config"] is not None
    assert "встроенные значения" in status["source"]

    target = data_access.quick_jump_target("no-such-record")
    assert target["available"] is False
    assert "не найдена" in target["message"]


def test_blind_loaders_drop_service_fields_and_ppg(monkeypatch, tmp_path):
    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / "windows.csv").write_text(
        "window_id,fs,duration_s,n_samples,record_id,patient_id,split\n"
        "W0001,125,30.0,3750,rec-1,pat-1,train\n"
    )
    np.savez(
        blind / "signals.npz",
        **{"W0001_ecg": np.zeros(10), "W0001_ppg": np.ones(10)},
    )
    monkeypatch.setattr(data_access, "BLIND_DIR", blind)

    windows = data_access.load_blind_windows()
    assert windows == {
        "W0001": {
            "window_id": "W0001",
            "fs": 125,
            "duration_s": 30.0,
            "n_samples": 3750,
        }
    }
    signals = data_access.load_blind_signals()
    assert set(signals) == {"W0001"}
    assert set(signals["W0001"]) == {"ecg"}
    assert np.array_equal(signals["W0001"]["ecg"], np.zeros(10))


def test_blind_loaders_use_explicit_run_dir(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    blind = run_dir / "blind"
    blind.mkdir(parents=True)
    (blind / "windows.csv").write_text("window_id,fs,duration_s\nW0001,100,10.0\n")
    np.savez(blind / "signals.npz", **{"W0001_ecg": np.arange(10, dtype=float)})
    (run_dir / "instruction.md").write_text("инструкция из run-каталога")
    code_root = tmp_path / "code"
    code_root.mkdir()
    monkeypatch.setattr(data_access, "CODE_ROOT", code_root)

    windows = data_access.load_blind_windows(run_dir)
    assert windows["W0001"]["n_samples"] == 1000
    signals = data_access.load_blind_signals(run_dir)
    assert set(signals) == {"W0001"}
    assert data_access.load_blind_instruction(run_dir) == ("инструкция из run-каталога")
    with pytest.raises(ValueError, match="Слепой набор не найден"):
        data_access.load_blind_windows(tmp_path / "missing")


def test_blind_instruction_prefers_docs_over_run_copy(monkeypatch, tmp_path):
    code_root = tmp_path / "code"
    docs = code_root / "docs"
    docs.mkdir(parents=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(data_access, "CODE_ROOT", code_root)
    monkeypatch.setattr(data_access, "MANUAL_REVIEW_DIR", run_dir)

    (run_dir / "instruction.md").write_text("старая инструкция")
    assert data_access.load_blind_instruction() == "старая инструкция"

    (docs / "reviewer-instruction.md").write_text("актуальная инструкция")
    assert data_access.load_blind_instruction() == "актуальная инструкция"

    (docs / "reviewer-instruction.md").unlink()
    (run_dir / "instruction.md").unlink()
    assert "не найдена" in data_access.load_blind_instruction()


def test_metrics_match_evaluate_review_and_metrics_from_counts():
    config = data_access.working_config()
    spec = data_access.find_record("synthetic:deleted_peak")
    assert spec is not None
    state = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        detector=data_access.default_detector(config),
        mode="v2_ecg",
        threshold=data_access.default_threshold(config, "v2_ecg"),
        config=config,
        use_passed_peaks=True,
    )
    assert state.metrics is not None
    counts = state.metrics["counts"]
    assert state.metrics["metrics"] == metrics_from_counts(counts)

    windows = {
        "W1": {
            "fs": state.fs,
            "n_samples": len(state.y),
            "duration_s": len(state.y) / state.fs,
        }
    }
    signals = {"W1": {"ecg": state.y[:, 0]}}
    labels = {
        "W1": Label(
            window_id="W1",
            reviewer="r",
            peaks=tuple(int(p) for p in state.reference_peaks),
            unreadable=(),
            corrected=False,
            action="accept",
            status="completed",
            fs=state.fs,
        )
    }
    proposals = {
        "W1": {
            "neurokit": {
                "peaks": tuple(int(p) for p in state.peaks),
                "decisions": tuple(r.label for r in state.records),
                "has_decisions": True,
            }
        }
    }
    review = evaluate_review(
        labels, windows, signals, proposals=proposals, methods=["neurokit"]
    )
    review_counts = review["methods"]["neurokit"]["counts"]
    assert counts["proposed"] == review_counts["proposed"]
    assert counts["issued"] == review_counts["accepted"]
    assert counts["review"] == review_counts["review"]
    assert counts["reject"] == review_counts["rejected"]
    assert counts["matched"] == review_counts["matched"]
    assert counts["reference"] == review_counts["reference"]
    assert counts["bad"] == review_counts["bad"]
    review_metrics = review["methods"]["neurokit"]["metrics"]
    detector_metrics = review["methods"]["neurokit"]["detector"]["metrics"]
    for name in ("se", "ppv", "f1"):
        assert state.metrics["metrics"][name]["value"] == pytest.approx(
            detector_metrics[name]["value"]
        )
    for name in ("mae", "over50", "coverage", "retained", "wrong"):
        assert state.metrics["metrics"][name]["value"] == pytest.approx(
            review_metrics[name]["value"]
        )


def _write_mimic_segment(
    root: Path,
    record: str,
    seg: str,
    channels: list[str],
    fs: int = 125,
    n: int = 100,
) -> None:
    patient_dir = root / "p00" / "p000001"
    patient_dir.mkdir(parents=True, exist_ok=True)
    master = patient_dir / f"{record}-0001.hea"
    master.write_text(f"{record}-0001 1 {fs} {n}\n{seg} {n}\n")
    lines = [f"{seg} {len(channels)} {fs} {n}"]
    for name in channels:
        lines.append(f"{seg}.dat 16 200 12 0 0 0 0 {name}")
    (patient_dir / f"{seg}.hea").write_text("\n".join(lines) + "\n")
    (patient_dir / f"{seg}.dat").write_bytes(b"")


@pytest.mark.parametrize(
    ("available", "expected_ecg", "expected_ppg", "expected_channels"),
    [
        (["PLETH", "RESP", "I"], "I", "PLETH", ("I", "PLETH")),
        (["V", "PLETH"], "V", "PLETH", ("V", "PLETH")),
        (["RESP", "PLETH"], None, "PLETH", ("PLETH",)),
        (["II", "PLETH"], "II", "PLETH", ("II", "PLETH")),
        (["RESP"], None, None, ()),
    ],
)
def test_mimic_channel_selection_by_name(
    tmp_path, available, expected_ecg, expected_ppg, expected_channels
):
    _write_mimic_segment(tmp_path, "p000001-0001", "seg1", available)
    groups = data_access._mimic_groups(tmp_path)
    if not expected_channels:
        assert groups == ()
        return
    assert len(groups) == 1
    spec = groups[0].segments[0]
    assert spec.ecg_channel == expected_ecg
    assert spec.ppg_channel == expected_ppg
    assert spec.channels == expected_channels
    assert spec.has_ecg is (expected_ecg is not None)
    assert spec.has_ppg is (expected_ppg is not None)


def test_mimic_3346682_0002_uses_lead_i_not_pleth():
    found = data_access.find_record_by_segment("3346682_0002")
    if found is None:
        pytest.skip("нет локального сегмента 3346682_0002")
    _, spec = found
    assert spec.ecg_channel == "I"
    assert spec.ppg_channel == "PLETH"
    assert spec.channels == ("I", "PLETH")


def test_no_ecg_channel_disables_detection(monkeypatch):
    spec = data_access.RecordSpec(
        id="mimic:test:no_ecg",
        kind="mimic",
        title="MIMIC: test / no_ecg",
        fs=100,
        n_samples=3000,
        channels=("PLETH",),
        ecg_channel=None,
        ppg_channel="PLETH",
    )
    monkeypatch.setattr(
        data_access, "load_signal_slice", lambda *args, **kwargs: np.zeros((3000, 1))
    )
    config = data_access.working_config()
    state = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
    )
    assert state.peaks.size == 0
    assert state.visible_records == []
    assert state.counts["proposed"] == 0
    assert any("ЭКГ-отведение не найдено" in message for message in state.messages)


def test_signal_figure_labels_real_channels(monkeypatch):
    from app import components

    spec = data_access.RecordSpec(
        id="mimic:test:labels",
        kind="mimic",
        title="MIMIC: test / labels",
        fs=100,
        n_samples=3000,
        channels=("I", "PLETH"),
        ecg_channel="I",
        ppg_channel="PLETH",
    )
    ecg = data_access._synthetic_full("regular", 100)[0][:, 0]
    ppg = np.sin(np.arange(3000) / 100.0 * 2 * np.pi * 1.2)
    arr = np.column_stack([ecg, ppg])
    monkeypatch.setattr(
        data_access, "load_signal_slice", lambda *args, **kwargs: arr.copy()
    )
    config = data_access.working_config()
    state = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
    )
    fig = components.build_signal_figure(state)
    titles = [annotation.text for annotation in fig.layout.annotations]
    assert "ЭКГ (отведение I)" in titles
    assert "PPG (PLETH)" in titles
    names = [trace.name for trace in fig.data]
    assert any(name.startswith("ЭКГ (отведение I)") for name in names)
    assert any(name.startswith("PPG (PLETH)") for name in names)


def test_signal_figure_no_ecg_shows_ppg_only(monkeypatch):
    from app import components

    spec = data_access.RecordSpec(
        id="mimic:test:no_ecg_figure",
        kind="mimic",
        title="MIMIC: test / no_ecg_figure",
        fs=100,
        n_samples=3000,
        channels=("PLETH",),
        ecg_channel=None,
        ppg_channel="PLETH",
    )
    ppg = np.sin(np.arange(3000) / 100.0 * 2 * np.pi * 1.2)[:, None]
    monkeypatch.setattr(
        data_access, "load_signal_slice", lambda *args, **kwargs: ppg.copy()
    )
    config = data_access.working_config()
    state = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
    )
    fig = components.build_signal_figure(state)
    titles = [annotation.text for annotation in fig.layout.annotations]
    assert "PPG (PLETH)" in titles
    assert all("ЭКГ" not in title for title in titles)
    names = [trace.name for trace in fig.data]
    assert all("ЭКГ" not in name for name in names)


def test_legacy_threshold_applies_to_main_result_on_x02():
    spec = data_access.find_record("apnea:x02")
    if spec is None:
        pytest.skip("нет локальной записи x02")
    config = data_access.working_config()
    data_access.clear_caches()
    kwargs = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="legacy",
        config=config,
    )
    states = {
        threshold: data_access.compute_signal_state(spec, threshold=threshold, **kwargs)
        for threshold in (0.30, 0.65, 0.95)
    }
    assert [states[t].counts["accept"] for t in (0.30, 0.65, 0.95)] == [40, 38, 0]
    assert all(states[t].counts["proposed"] == 40 for t in (0.30, 0.65, 0.95))
    base = states[0.30]
    for threshold in (0.65, 0.95):
        assert np.array_equal(states[threshold].y, base.y)
        assert np.array_equal(states[threshold].peaks, base.peaks)
    assert states[0.30].legacy_counts["accept"] == 38
    assert states[0.95].legacy_counts["accept"] == 38
    assert states[0.30].legacy_threshold == pytest.approx(0.65)


def test_legacy_threshold_applies_to_synthetic(monkeypatch):
    spec = data_access.find_record("synthetic:deleted_peak")
    assert spec is not None
    config = data_access.working_config()
    x, truth, _ = data_access._synthetic_full("deleted_peak", spec.fs)
    y = x.copy()
    for index in range(2, len(truth), 3):
        peak = int(truth[index])
        lo = max(0, peak - int(0.12 * spec.fs))
        hi = min(len(y), peak + int(0.12 * spec.fs))
        y[lo:hi, 0] *= 0.2
    monkeypatch.setattr(
        data_access, "load_signal_slice", lambda *args, **kwargs: y.copy()
    )
    kwargs = dict(
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="legacy",
        config=config,
        use_passed_peaks=True,
    )
    low = data_access.compute_signal_state(spec, threshold=0.30, **kwargs)
    high = data_access.compute_signal_state(spec, threshold=0.95, **kwargs)
    assert low.counts["accept"] > high.counts["accept"]
    assert low.counts["proposed"] == high.counts["proposed"]
    assert np.array_equal(low.peaks, high.peaks)
    assert np.array_equal(low.y, high.y)


@pytest.mark.parametrize(
    ("name", "expected_rr_s"),
    [
        ("3346682_0003", 75.656),
        ("3034224_0060", 117.288),
        ("x30", 46.120),
    ],
)
def test_control_case_uses_saved_stream_and_shows_rejected_interval(
    name, expected_rr_s
):
    target = data_access.quick_jump_target(name)
    if not target.get("available"):
        pytest.skip(f"нет локальной записи {name}")
    if target.get("control_case") != name:
        pytest.skip(f"нет сохранённого потока или сводки для {name}")
    found = data_access.find_record_by_segment(name)
    assert found is not None
    _, spec = found
    config = data_access.working_config()
    state = data_access.compute_signal_state(
        spec,
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector=target["detector"] or data_access.default_detector(config),
        mode="v2_ecg",
        threshold=data_access.default_threshold(config, "v2_ecg"),
        config=config,
        control_case=name,
    )
    assert state.control_case == name
    assert any("Контрольный случай" in message for message in state.messages)
    matches = [
        record
        for record in state.visible_records
        if abs(record.duration_s - expected_rr_s) < 1e-3
    ]
    assert matches, [round(record.duration_s, 3) for record in state.visible_records]
    record = matches[0]
    assert record.label == "reject"
    assert record.score == pytest.approx(0.0)


def test_control_case_3034224_0060_free_recalc_differs():
    target = data_access.quick_jump_target("3034224_0060")
    if not target.get("available") or target.get("control_case") != "3034224_0060":
        pytest.skip("нет локальной записи или сохранённого потока 3034224_0060")
    found = data_access.find_record_by_segment("3034224_0060")
    assert found is not None
    _, spec = found
    config = data_access.working_config()
    kwargs = dict(
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector=target["detector"] or "neurokit",
        mode="v2_ecg",
        threshold=data_access.default_threshold(config, "v2_ecg"),
        config=config,
    )
    control = data_access.compute_signal_state(
        spec, control_case="3034224_0060", **kwargs
    )
    free = data_access.compute_signal_state(spec, control_case=None, **kwargs)
    assert any(
        abs(record.duration_s - 117.288) < 1e-3 and record.label == "reject"
        for record in control.visible_records
    )
    assert max(record.duration_s for record in free.visible_records) < 1.0


def test_frozen_config_fallback_reports_real_source(monkeypatch, tmp_path):
    next_config = tmp_path / "next.json"
    next_config.write_text(
        json.dumps(
            {
                "seed": 20261219,
                "context_s": 5,
                "threshold": 0.65,
                "levels": [0.25, 0.55, 0.85],
                "rejection_mode": "v2_ecg",
                "ppg_mode": "off",
                "primary_detector": "neurokit",
                "detectors": ["xqrs", "neurokit"],
                "rejection_v2": {"accept_threshold": 0.75, "reject_threshold": 0.35},
                "noise_v2": {},
            }
        )
    )
    monkeypatch.setattr(
        data_access, "FROZEN_CONFIG_PATH", tmp_path / "missing-frozen.json"
    )
    monkeypatch.setattr(data_access, "NEXT_CONFIG_PATH", next_config)
    status = data_access.frozen_config_status()
    assert status["ok"] is False
    assert status["frozen"] is False
    assert status["source"] == "configs/next.json"
    assert "не зафиксированная" in status["reason"]
    assert data_access.default_threshold(status["config"], "v2_ecg") == pytest.approx(
        0.75
    )

    bad = tmp_path / "frozen_config.json"
    bad.write_text("{broken")
    monkeypatch.setattr(data_access, "FROZEN_CONFIG_PATH", bad)
    status = data_access.frozen_config_status()
    assert status["ok"] is False
    assert status["source"] == "configs/next.json"
    assert "не зафиксированная" in status["reason"]
    assert data_access.default_threshold(status["config"], "v2_ecg") == pytest.approx(
        0.75
    )

    monkeypatch.setattr(data_access, "NEXT_CONFIG_PATH", tmp_path / "missing-next.json")
    status = data_access.frozen_config_status()
    assert status["ok"] is False
    assert status["source"] == "встроенные значения"
    assert "не зафиксированная" in status["reason"]


def _copy_frozen_run(monkeypatch, tmp_path: Path) -> Path:
    source = data_access.FROZEN_RUN_DIR
    if not (source / "frozen_config.json").exists():
        pytest.skip("нет замороженного прогона results/next/20261221-audit")
    target = tmp_path / "frozen-run"
    target.mkdir()
    for name in ("frozen_config.json", "frozen_params.json", "manifest.json"):
        shutil.copy2(source / name, target / name)
    monkeypatch.setattr(
        data_access, "FROZEN_CONFIG_PATH", target / "frozen_config.json"
    )
    monkeypatch.setattr(
        data_access, "FROZEN_PARAMS_PATH", target / "frozen_params.json"
    )
    monkeypatch.setattr(data_access, "FROZEN_MANIFEST_PATH", target / "manifest.json")
    return target


def _tamper_json(path: Path, mutate) -> None:
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


@pytest.mark.parametrize(
    ("filename", "mutate"),
    [
        (
            "manifest.json",
            lambda payload: payload.__setitem__(
                "frozen_selected", {**payload["frozen_selected"], "threshold": 0.5}
            ),
        ),
        (
            "manifest.json",
            lambda payload: payload.__setitem__("config_sha256", "0" * 64),
        ),
        (
            "manifest.json",
            lambda payload: payload.__setitem__("protocol_sha256", "0" * 64),
        ),
        (
            "frozen_params.json",
            lambda payload: payload.__setitem__(
                "rejection_v2", {**payload["rejection_v2"], "accept_threshold": 0.9}
            ),
        ),
        (
            "frozen_params.json",
            lambda payload: payload.__setitem__("seed", 1),
        ),
        (
            "frozen_params.json",
            lambda payload: payload.__setitem__("detectors", ["xqrs"]),
        ),
    ],
)
def test_frozen_config_status_matches_cli_validation_on_tampering(
    monkeypatch, tmp_path, filename, mutate
):
    target = _copy_frozen_run(monkeypatch, tmp_path)
    valid = data_access.frozen_config_status()
    assert valid["ok"] is True
    assert valid["frozen"] is True
    assert valid["source"] == "frozen_config.json"

    _tamper_json(target / filename, mutate)
    status = data_access.frozen_config_status()
    assert status["ok"] is False
    assert status["frozen"] is False
    assert status["source"] in ("configs/next.json", "встроенные значения")
    assert "не зафиксированная" in status["reason"]
    assert status["config"] is not None

    review_evaluate = _load_review_evaluate_module()
    validation = review_evaluate.validate_frozen_run(target)
    assert validation["ok"] is False
    assert validation["reason"]
    assert validation["reason"] in status["reason"]


def test_visible_slice_metrics_complete_only_when_reference_inside():
    config = data_access.working_config()
    spec = data_access.find_record("synthetic:deleted_peak")
    assert spec is not None
    kwargs = dict(
        detector=data_access.default_detector(config),
        mode="v2_ecg",
        threshold=data_access.default_threshold(config, "v2_ecg"),
        config=config,
        use_passed_peaks=True,
    )
    partial = data_access.compute_signal_state(
        spec,
        start_s=spec.default_start_s,
        end_s=spec.default_end_s,
        **kwargs,
    )
    assert partial.metrics is not None
    assert partial.metrics["counts"]["complete"] is False
    assert partial.metrics["metrics"]["wrong"]["value"] is None
    assert partial.metrics["metrics"]["wrong"]["status"] == "нет оценки"

    full = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        **kwargs,
    )
    assert full.metrics is not None
    assert full.metrics["counts"]["complete"] is True
    assert full.metrics["metrics"]["wrong"]["value"] == pytest.approx(0.0)
    assert (
        full.metrics["metrics"]["wrong"]["denominator"]
        == full.metrics["counts"]["issued"]
    )


def test_peak_source_passed_and_detected(monkeypatch):
    config = data_access.working_config()
    spec = data_access.find_record("synthetic:deleted_peak")
    assert spec is not None

    def fail_detect(*args, **kwargs):
        raise AssertionError("детектор не должен вызываться для переданных пиков")

    monkeypatch.setattr(data_access, "_detect_cached", fail_detect)
    passed = data_access.compute_signal_state(
        spec,
        start_s=spec.default_start_s,
        end_s=spec.default_end_s,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
        use_passed_peaks=True,
    )
    assert passed.peak_source == "passed"
    assert passed.detector == "passed"
    assert passed.requested_detector == "neurokit"
    assert "Переданные пики" in passed.peak_source_label
    assert passed.use_passed_peaks is True

    monkeypatch.undo()
    regular = data_access.find_record("synthetic:regular")
    assert regular is not None
    detected = data_access.compute_signal_state(
        regular,
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
        use_passed_peaks=False,
    )
    assert detected.peak_source == "detected"
    assert detected.detector == "neurokit"
    assert detected.requested_detector == "neurokit"
    assert detected.peak_source_label == "Найденные пики (neurokit)"
    assert detected.use_passed_peaks is False


def _require_control_case(name: str):
    target = data_access.quick_jump_target(name)
    if not target.get("available") or target.get("control_case") != name:
        pytest.skip(f"нет локальной записи или сохранённого случая {name}")
    found = data_access.find_record_by_segment(name)
    assert found is not None
    return target, found[1]


def test_saved_control_case_peak_source_and_detector_label():
    name = "3346682_0003"
    target, spec = _require_control_case(name)
    summary = data_access.control_case_summary(name)
    assert summary is not None
    config = data_access.working_config()
    state = data_access.compute_signal_state(
        spec,
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector=target["detector"],
        mode="v2_ecg",
        threshold=0.6,
        config=config,
        control_case=name,
    )
    assert state.control_case == name
    assert state.peak_source == "saved_stream"
    assert state.detector == summary["method"]
    assert state.requested_detector == target["detector"]
    assert summary["method"] in state.peak_source_label
    assert state.use_passed_peaks is False


def test_saved_control_case_resets_on_detector_change_and_runs_new_detection(
    monkeypatch,
):
    name = "3346682_0003"
    target, spec = _require_control_case(name)
    summary = data_access.control_case_summary(name)
    assert summary is not None
    assert summary["method"] == "xqrs"
    config = data_access.working_config()
    data_access.clear_caches()
    called: list[str] = []
    original = data_access._detect_cached

    def counting(y, fs, method):
        called.append(method)
        return original(y, fs, method)

    monkeypatch.setattr(data_access, "_detect_cached", counting)
    state = data_access.compute_signal_state(
        spec,
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=config,
        control_case=name,
    )
    assert state.control_case is None
    assert state.peak_source == "detected"
    assert state.detector == "neurokit"
    assert state.requested_detector == "neurokit"
    assert state.peak_source_label == "Найденные пики (neurokit)"
    assert "neurokit" in called
    assert any(
        "сохранённый" in message and "свободный расчёт" in message
        for message in state.messages
    )


def test_saved_control_case_resets_on_noise_and_window_change():
    name = "3346682_0003"
    target, spec = _require_control_case(name)
    config = data_access.working_config()
    base = dict(
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector=target["detector"],
        mode="v2_ecg",
        threshold=0.6,
        config=config,
        control_case=name,
    )
    noisy = data_access.compute_signal_state(
        spec,
        **base,
        noise_kind="motion",
        noise_variant="center",
        noise_level=0.55,
        seed=42,
    )
    assert noisy.control_case is None
    assert noisy.peak_source == "detected"
    assert any("помеха" in message for message in noisy.messages)

    narrow = data_access.compute_signal_state(
        spec, **{**base, "start_s": 0.0, "end_s": 5.0}
    )
    assert narrow.control_case is None
    assert narrow.peak_source == "detected"
    assert any("не попадает в выбранное окно" in message for message in narrow.messages)


def test_saved_control_case_keeps_stream_on_threshold_and_mode_change():
    name = "3346682_0003"
    target, spec = _require_control_case(name)
    summary = data_access.control_case_summary(name)
    assert summary is not None
    config = data_access.working_config()
    base = dict(
        start_s=target["start_s"],
        end_s=target["end_s"],
        detector=target["detector"],
        config=config,
        control_case=name,
    )
    baseline = data_access.compute_signal_state(
        spec, **base, mode="v2_ecg", threshold=0.6
    )
    changed_threshold = data_access.compute_signal_state(
        spec, **base, mode="v2_ecg", threshold=0.4
    )
    changed_mode = data_access.compute_signal_state(
        spec, **base, mode="v2_ppg", threshold=0.6
    )
    for state in (baseline, changed_threshold, changed_mode):
        assert state.control_case == name
        assert state.peak_source == "saved_stream"
        assert state.detector == summary["method"]
        assert np.array_equal(state.peaks, baseline.peaks)


def test_control_case_incompatibility_branches(monkeypatch):
    spec = data_access.RecordSpec(
        id="mimic:test:seg",
        kind="mimic",
        title="MIMIC: test / seg",
        fs=100,
        n_samples=1000,
        segment="seg",
        record="test",
        segment_offset=50,
    )
    summary = {
        "name": "case",
        "method": "xqrs",
        "fs": 100,
        "start": 150,
        "end": 250,
        "duration_s": 1.0,
        "decision": "reject",
        "reasons": (),
        "score": 0.0,
        "legacy_score": None,
        "legacy_decision": None,
        "flat_s": None,
    }
    monkeypatch.setattr(data_access, "control_case_summary", lambda name: summary)
    monkeypatch.setattr(
        data_access, "find_record_by_segment", lambda name: (None, spec)
    )

    assert (
        data_access._control_case_incompatibility(
            spec,
            "case",
            detector="xqrs",
            vis_start=100,
            vis_end=300,
            noise_kind="none",
        )
        is None
    )
    assert "другим методом" in data_access._control_case_incompatibility(
        spec,
        "case",
        detector="neurokit",
        vis_start=100,
        vis_end=300,
        noise_kind="none",
    )
    assert "помеха" in data_access._control_case_incompatibility(
        spec,
        "case",
        detector="xqrs",
        vis_start=100,
        vis_end=300,
        noise_kind="motion",
    )
    assert "не попадает в выбранное окно" in data_access._control_case_incompatibility(
        spec,
        "case",
        detector="xqrs",
        vis_start=100,
        vis_end=200,
        noise_kind="none",
    )
    other = data_access.RecordSpec(
        id="mimic:test:other",
        kind="mimic",
        title="MIMIC: test / other",
        fs=100,
        n_samples=1000,
        segment="other",
        record="test",
    )
    assert "другой записи" in data_access._control_case_incompatibility(
        other,
        "case",
        detector="xqrs",
        vis_start=100,
        vis_end=300,
        noise_kind="none",
    )
    monkeypatch.setattr(
        data_access, "control_case_summary", lambda name: {**summary, "fs": 125}
    )
    assert "не совпадает" in data_access._control_case_incompatibility(
        spec,
        "case",
        detector="xqrs",
        vis_start=100,
        vis_end=300,
        noise_kind="none",
    )
