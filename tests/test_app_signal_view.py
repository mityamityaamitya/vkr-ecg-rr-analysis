"""Тесты чистых функций app.signal_view без запуска Streamlit."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from app import explanations, signal_view


def _config() -> dict:
    return {
        "seed": 20261219,
        "primary_detector": "neurokit",
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.6, "reject_threshold": 0.35},
    }


def _settings() -> signal_view.SignalSettings:
    return signal_view.default_signal_settings(_config())


def _state(**overrides):
    base = {
        "spec": SimpleNamespace(id="synthetic:deleted_peak"),
        "vis_start": 650,
        "vis_end": 1050,
        "detector": "neurokit",
        "noise_key": "synthetic:deleted_peak:150:1450",
        "details": [],
        "visible_records": [object(), object(), object()],
        "selected_rr": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_default_signal_settings_from_config():
    settings = _settings()
    assert settings.group == "synthetic:deleted_peak"
    assert settings.segment == "synthetic:deleted_peak"
    assert settings.start_s == pytest.approx(6.5)
    assert settings.end_s == pytest.approx(10.5)
    assert settings.detector == "neurokit"
    assert settings.mode == "v2_ecg"
    assert settings.threshold == pytest.approx(0.6)
    assert settings.noise_kind == "none"
    assert settings.noise_variant == "control"
    assert settings.noise_channel == "ecg"
    assert settings.noise_level == pytest.approx(0.25)
    assert settings.seed == 20261219
    assert settings.show_other is False
    assert settings.show_original is True
    assert settings.show_ppg is True
    assert settings.selected_rr is None
    assert settings.control_case is None


def test_default_signal_settings_uses_config_values():
    config = {
        "seed": 42,
        "primary_detector": "xqrs",
        "threshold": 0.65,
        "rejection_v2": {"accept_threshold": 0.75, "reject_threshold": 0.35},
    }
    settings = signal_view.default_signal_settings(config)
    assert settings.detector == "xqrs"
    assert settings.threshold == pytest.approx(0.75)
    assert settings.seed == 42


def test_compute_kwargs_same_for_normal_and_free_calculation():
    settings = _settings()
    normal = signal_view.compute_kwargs(
        settings, control_case="3034224_0060", use_passed_peaks=False
    )
    free = signal_view.compute_kwargs(
        settings, control_case=None, use_passed_peaks=False
    )
    assert set(normal) == set(free)
    assert "config" not in normal
    assert normal["control_case"] == "3034224_0060"
    assert free["control_case"] is None
    for key in normal:
        if key == "control_case":
            continue
        assert normal[key] == free[key]
    assert normal["start_s"] == pytest.approx(6.5)
    assert normal["end_s"] == pytest.approx(10.5)
    assert normal["detector"] == "neurokit"
    assert normal["mode"] == "v2_ecg"
    assert normal["threshold"] == pytest.approx(0.6)
    assert normal["noise_kind"] == "none"
    assert normal["noise_variant"] == "control"
    assert normal["noise_channel"] == "ecg"
    assert normal["noise_level"] == pytest.approx(0.25)
    assert normal["seed"] == 20261219
    assert normal["use_passed_peaks"] is False


def test_compute_kwargs_use_passed_peaks_flag():
    settings = _settings()
    kwargs = signal_view.compute_kwargs(settings, use_passed_peaks=True)
    assert kwargs["use_passed_peaks"] is True
    assert kwargs["control_case"] is None


def test_detect_transition_none_previous():
    assert signal_view.detect_transition(None, _settings()) is None


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ({"group": "synthetic:regular"}, "group"),
        ({"segment": "other-segment"}, "segment"),
        ({"start_s": 7.0}, "bounds"),
        ({"end_s": 11.0}, "bounds"),
        ({"detector": "xqrs"}, "detector"),
        ({"noise_kind": "motion"}, "noise"),
        ({"noise_variant": "center"}, "noise"),
        ({"noise_channel": "ppg"}, "noise"),
        ({"noise_level": 0.55}, "noise"),
        ({"seed": 42}, "noise"),
    ],
)
def test_detect_transition_resets_control_case_and_selection(change, kind):
    previous = _settings()
    current = replace(previous, **change)
    transition = signal_view.detect_transition(previous, current)
    assert transition is not None
    assert transition.kind == kind
    assert transition.reset_control_case is True
    assert transition.reset_selection is True
    assert transition.message == explanations.explain_transition(kind)


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ({"mode": "legacy"}, "mode"),
        ({"threshold": 0.4}, "threshold"),
    ],
)
def test_detect_transition_keeps_stream_for_mode_and_threshold(change, kind):
    previous = _settings()
    current = replace(previous, **change)
    transition = signal_view.detect_transition(previous, current)
    assert transition is not None
    assert transition.kind == kind
    assert transition.reset_control_case is False
    assert transition.reset_selection is False
    assert transition.message == explanations.explain_transition(kind)


@pytest.mark.parametrize(
    "change",
    [
        {"show_other": True},
        {"show_original": False},
        {"show_ppg": False},
        {"selected_rr": 2},
        {"control_case": "3034224_0060"},
    ],
)
def test_detect_transition_ignores_display_and_selection(change):
    previous = _settings()
    current = replace(previous, **change)
    assert signal_view.detect_transition(previous, current) is None


def test_detect_transition_priority_group_over_bounds():
    previous = _settings()
    current = replace(previous, group="synthetic:regular", start_s=0.0, end_s=30.0)
    transition = signal_view.detect_transition(previous, current)
    assert transition is not None
    assert transition.kind == "group"


def test_figure_key_changes_on_window_detector_noise_and_length():
    base = signal_view.figure_key(_state())
    assert signal_view.figure_key(_state()) == base
    assert signal_view.figure_key(_state(vis_start=700)) != base
    assert signal_view.figure_key(_state(vis_end=1100)) != base
    assert signal_view.figure_key(_state(detector="xqrs")) != base
    assert signal_view.figure_key(_state(noise_key="other")) != base
    assert (
        signal_view.figure_key(
            _state(
                details=[
                    {
                        "kind": "motion",
                        "variant": "center",
                        "channel": "ecg",
                        "start": 0,
                        "stop": 100,
                        "seed": 42,
                        "snr_db": 10.0,
                    }
                ]
            )
        )
        != base
    )
    assert signal_view.figure_key(_state(visible_records=[object()])) != base


def test_figure_key_ignores_selected_rr():
    base = signal_view.figure_key(_state(selected_rr=None))
    assert signal_view.figure_key(_state(selected_rr=2)) == base


def test_settings_round_trip_through_session_state(monkeypatch):
    fake_state: dict[str, object] = {}
    monkeypatch.setattr(signal_view.st, "session_state", fake_state)
    settings = replace(
        _settings(),
        detector="xqrs",
        mode="legacy",
        threshold=0.4,
        noise_kind="motion",
        noise_variant="center",
        noise_level=0.55,
        seed=42,
        show_other=True,
        selected_rr=2,
        control_case="3034224_0060",
    )
    signal_view.apply_settings(settings)
    assert signal_view.settings_from_state() == settings
