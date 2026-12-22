"""Точка входа локального приложения ВКР (Streamlit + Plotly)."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for _path in (CODE_ROOT, CODE_ROOT / "src"):
    _text = str(_path)
    while _text in sys.path:
        sys.path.remove(_text)
    sys.path.insert(0, _text)
while str(APP_DIR) in sys.path:
    sys.path.remove(str(APP_DIR))

import streamlit as st  # noqa: E402

from app import blind_mode, data_access, roles, signal_mode, state  # noqa: E402
from vkr.review import STATUS_UNFINISHED  # noqa: E402


def _blind_unfinished() -> bool:
    session = st.session_state.get(state.KEY_BLIND_SESSION)
    if session is None:
        return False
    try:
        return bool(session.current_state.status == STATUS_UNFINISHED)
    except AttributeError, IndexError, ValueError:
        return False


def _reset_blind_session() -> None:
    """Сбрасывает кэш сессии при смене рабочего каталога или профиля."""
    st.session_state[state.KEY_BLIND_SESSION] = None
    st.session_state[state.KEY_BLIND_SESSION_KEY] = None
    for key in (
        state.KEY_BLIND_WINDOW,
        state.KEY_BLIND_NOTES,
        state.KEY_BLIND_SELECTED_PEAK,
        state.KEY_BLIND_LAST_SELECTION,
        state.KEY_BLIND_MOVE_MODE,
    ):
        st.session_state.pop(key, None)


def _render_author_run_dir_selector(current: Path) -> Path:
    run_dirs = roles.list_run_dirs(data_access.CODE_ROOT, current=current)
    options = [roles.display_run_dir(path, data_access.CODE_ROOT) for path in run_dirs]
    mapping = dict(zip(options, run_dirs))
    current_label = roles.display_run_dir(current, data_access.CODE_ROOT)
    if current_label not in mapping:
        options.append(current_label)
        mapping[current_label] = current
    if st.session_state.get(state.KEY_RUN_DIR_SELECT) not in options:
        st.session_state[state.KEY_RUN_DIR_SELECT] = current_label
    selected = st.selectbox(
        "Рабочий каталог разметки",
        options,
        key=state.KEY_RUN_DIR_SELECT,
    )
    selected_path = mapping.get(selected, current)
    previous = st.session_state.get(state.KEY_RUN_DIR)
    if previous is not None and str(previous) != str(selected_path):
        _reset_blind_session()
    st.session_state[state.KEY_RUN_DIR] = str(selected_path)
    return selected_path


def _render_presentation_sidebar() -> None:
    """Минимальный сайдбар роли защиты: без разметки и выбора рецензента."""
    with st.sidebar:
        st.title("ВКР: RR-интервалы")
        status = data_access.frozen_config_status()
        config = status.get("config") or {}
        if status.get("ok"):
            st.success(
                "Рабочая конфигурация: frozen_config.json · "
                f"режим {config.get('rejection_mode')} · порог "
                f"{data_access.default_threshold(config, 'v2_ecg'):.2f} · "
                f"детектор {data_access.default_detector(config)} · "
                f"context_s {data_access.context_s(config):.0f} с"
            )
        else:
            st.warning(
                "Рабочая конфигурация не проверена: "
                f"{status.get('reason')}. Источник: {status.get('source')}."
            )
        st.caption("Синтетические примеры работают без локальной базы данных.")


def _render_sidebar(role: str, run_dir: Path, reviewer: str | None) -> Path:
    with st.sidebar:
        st.title("ВКР: RR-интервалы")
        if role == roles.ROLE_REVIEWER:
            st.caption(f"Рецензент: {reviewer}")
            st.caption(f"Рабочая папка: {run_dir.name}")
            st.caption(
                f"Слепой набор: {'есть' if (run_dir / 'blind').is_dir() else 'нет'}."
            )
            st.caption(
                "Доступны только ваши отметки и слепые окна; другие профили и "
                "подсказки алгоритма недоступны."
            )
            return run_dir
        st.radio(
            "Режим",
            [state.MODE_SIGNAL, state.MODE_BLIND],
            key=state.KEY_MODE,
            format_func=lambda value: (
                "Разбор сигнала" if value == state.MODE_SIGNAL else "Слепая разметка"
            ),
        )
        if role == roles.ROLE_AUTHOR:
            run_dir = _render_author_run_dir_selector(run_dir)
        else:
            st.caption(
                "Демонстрационный набор: "
                f"{roles.display_run_dir(run_dir, data_access.CODE_ROOT)}"
            )
        if st.session_state.pop(state.KEY_MODE_BLOCKED, False):
            st.warning(
                "Нельзя перейти в «Разбор сигнала», пока текущее окно слепой "
                "разметки не завершено. Завершите окно или сохраните черновик "
                "и завершите его."
            )
        mode = st.session_state.get(state.KEY_MODE, state.MODE_SIGNAL)
        if mode == state.MODE_SIGNAL:
            status = data_access.frozen_config_status()
            config = status.get("config") or {}
            if status.get("ok"):
                st.success(
                    "Рабочая конфигурация: frozen_config.json · "
                    f"режим {config.get('rejection_mode')} · порог "
                    f"{data_access.default_threshold(config, 'v2_ecg'):.2f} · "
                    f"детектор {data_access.default_detector(config)} · "
                    f"context_s {data_access.context_s(config):.0f} с"
                )
            else:
                st.warning(
                    "Рабочая конфигурация не проверена: "
                    f"{status.get('reason')}. Источник: {status.get('source')}."
                )
            st.caption(
                "Локальные данные: "
                f"Apnea-ECG {'есть' if data_access.APNEA_DIR.is_dir() else 'нет'}, "
                f"MIMIC {'есть' if data_access.MIMIC_DIR.is_dir() else 'нет'}, "
                "слепой набор "
                f"{'есть' if (run_dir / 'blind').is_dir() else 'нет'}."
            )
            st.caption("Синтетические примеры работают без локальной базы данных.")
        else:
            st.caption(
                f"Слепой набор: {'есть' if (run_dir / 'blind').is_dir() else 'нет'}."
            )
            st.caption(
                "В этом режиме доступны только анонимные окна и ЭКГ; "
                "параметры алгоритма скрыты."
            )
    return run_dir


def main() -> None:
    st.set_page_config(
        page_title="ВКР: разбор RR-интервалов",
        layout="wide",
    )
    state.init_state()
    launch = roles.parse_launch_config(
        code_root=data_access.CODE_ROOT,
        default_run_dir=data_access.MANUAL_REVIEW_DIR,
        demo_run_dir=data_access.DEMO_RUN_DIR,
    )
    if launch.error:
        st.error(launch.error)
        return
    role = launch.role
    if role == roles.ROLE_PRESENTATION:
        st.session_state[state.KEY_MODE] = state.MODE_SIGNAL
        st.session_state[state.KEY_LAST_MODE] = state.MODE_SIGNAL
        _render_presentation_sidebar()
        signal_mode.render()
        return
    if role == roles.ROLE_REVIEWER:
        st.session_state[state.KEY_MODE] = state.MODE_BLIND
        st.session_state[state.KEY_LAST_MODE] = state.MODE_BLIND
        run_dir = launch.run_dir
        if run_dir is None:
            st.error("Не указан рабочий каталог разметки.")
            return
        _render_sidebar(role, run_dir, launch.reviewer)
        blind_mode.render(
            run_dir=run_dir,
            reviewer=launch.reviewer,
            allow_agreement=False,
            allow_reviewer_switch=False,
        )
        return
    run_dir = launch.run_dir
    if run_dir is None:
        st.error("Не задан рабочий каталог разметки.")
        return
    if role == roles.ROLE_AUTHOR and not launch.run_dir_explicit:
        stored = st.session_state.get(state.KEY_RUN_DIR)
        if stored:
            run_dir = Path(stored)
    requested = st.session_state.get(state.KEY_MODE, state.MODE_SIGNAL)
    last = st.session_state.get(state.KEY_LAST_MODE, state.MODE_SIGNAL)
    if (
        last == state.MODE_BLIND
        and requested == state.MODE_SIGNAL
        and _blind_unfinished()
    ):
        st.session_state[state.KEY_MODE] = state.MODE_BLIND
        st.session_state[state.KEY_MODE_BLOCKED] = True
    run_dir = _render_sidebar(role, run_dir, None)
    mode = st.session_state.get(state.KEY_MODE, state.MODE_SIGNAL)
    if mode == state.MODE_SIGNAL:
        signal_mode.render()
    else:
        blind_mode.render(
            run_dir=run_dir,
            allow_agreement=True,
            allow_reviewer_switch=True,
        )
    st.session_state[state.KEY_LAST_MODE] = mode


if __name__ == "__main__":
    main()
