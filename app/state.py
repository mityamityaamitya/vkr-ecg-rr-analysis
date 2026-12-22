"""Ключи и вспомогательные функции session_state приложения."""

from __future__ import annotations

from typing import Any

import streamlit as st

MODE_SIGNAL = "signal"
MODE_BLIND = "blind"

KEY_MODE = "mode"
KEY_LAST_MODE = "_last_mode"
KEY_MODE_BLOCKED = "_mode_blocked"
KEY_RUN_DIR = "review_run_dir"
KEY_RUN_DIR_SELECT = "review_run_dir_select"

# Режим «Разбор сигнала».
KEY_SIGNAL_GROUP = "signal_group"
KEY_SIGNAL_SEGMENT = "signal_segment"
KEY_SIGNAL_START = "signal_start_s"
KEY_SIGNAL_END = "signal_end_s"
KEY_SIGNAL_DETECTOR = "signal_detector"
KEY_SIGNAL_MODE = "signal_mode"
KEY_SIGNAL_THRESHOLD = "signal_threshold"
KEY_SIGNAL_NOISE_KIND = "signal_noise_kind"
KEY_SIGNAL_NOISE_VARIANT = "signal_noise_variant"
KEY_SIGNAL_NOISE_CHANNEL = "signal_noise_channel"
KEY_SIGNAL_NOISE_LEVEL = "signal_noise_level"
KEY_SIGNAL_SEED = "signal_seed"
KEY_SIGNAL_SELECTED_RR = "signal_selected_rr"
KEY_SIGNAL_LAST_GROUP = "signal_last_group"
KEY_SIGNAL_LAST_SEGMENT = "signal_last_segment"
KEY_SIGNAL_FLASH = "signal_flash"
KEY_SIGNAL_SHOW_OTHER = "signal_show_other"
KEY_SIGNAL_SHOW_ORIGINAL = "signal_show_original"
KEY_SIGNAL_SHOW_PPG = "signal_show_ppg"
KEY_SIGNAL_EXAMPLE1_RR = "signal_example1_rr"
KEY_SIGNAL_EXAMPLE2_RR = "signal_example2_rr"
KEY_SIGNAL_CONTROL_CASE = "signal_control_case"
KEY_SIGNAL_LAST_SETTINGS = "signal_last_settings"
KEY_SIGNAL_LAST_WINDOW = "signal_last_window"

# Режим «Слепая разметка».
KEY_BLIND_REVIEWER = "blind_reviewer"
KEY_BLIND_WINDOW = "blind_window_select"
KEY_BLIND_SELECTED_PEAK = "blind_selected_peak"
KEY_BLIND_MOVE_MODE = "blind_move_mode"
KEY_BLIND_UNREADABLE_UNITS = "blind_unreadable_units"
KEY_BLIND_LAST_SELECTION = "blind_last_selection"
KEY_BLIND_FLASH = "blind_flash"
KEY_BLIND_SESSION = "blind_session"
KEY_BLIND_SESSION_KEY = "blind_session_key"
KEY_BLIND_NOTES = "blind_notes"
KEY_BLIND_AGREEMENT_INIT = "blind_agreement_initialized"
KEY_BLIND_AGREEMENT_FLASH = "blind_agreement_flash"


def ensure(key: str, default: Any) -> Any:
    """Возвращает значение из session_state, устанавливая default при отсутствии."""
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]


def flash(key: str, message: str) -> None:
    """Запоминает сообщение для показа после rerun."""
    st.session_state[key] = message


def pop_flash(key: str) -> str | None:
    """Забирает и очищает сообщение."""
    message = st.session_state.pop(key, None)
    return str(message) if message else None


def init_state() -> None:
    """Инициализирует общие ключи режима."""
    ensure(KEY_MODE, MODE_SIGNAL)
    ensure(KEY_LAST_MODE, MODE_SIGNAL)
