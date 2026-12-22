"""AppTest для режима «Разбор сигнала»."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

APP_PATH = str(CODE_ROOT / "app" / "app.py")


def _require_record(name: str) -> None:
    from app import data_access

    target = data_access.quick_jump_target(name)
    if not target.get("available"):
        pytest.skip(f"нет локальной записи {name} (data/)")


def _require_control_case(name: str) -> None:
    from app import data_access

    target = data_access.quick_jump_target(name)
    if not target.get("available"):
        pytest.skip(f"нет локальной записи {name} (data/)")
    if target.get("control_case") != name:
        pytest.skip(
            f"нет сохранённого потока или сводки для {name} "
            "(results/next/20261221-audit/repro)"
        )


def _require_x02_tables() -> None:
    from app import data_access

    if data_access.x02_whole_record_summary() is None:
        pytest.skip("нет таблиц x02 (results/next/20261221-audit/apnea)")


def _require_frozen_config() -> None:
    from app import data_access

    if not data_access.frozen_config_status().get("ok"):
        pytest.skip(
            "нет замороженной конфигурации "
            "(results/next/20261221-audit/frozen_config.json)"
        )


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def _chart_spec(at: AppTest, index: int = -1) -> dict:
    charts = at.get("plotly_chart")
    assert charts
    return json.loads(charts[index].proto.spec)


def _trace(spec: dict, name: str) -> dict:
    for trace in spec.get("data", []):
        if trace.get("name") == name:
            return trace
    raise AssertionError(
        f"нет trace {name!r}: {[t.get('name') for t in spec.get('data', [])]}"
    )


def _markdown_between(at: AppTest, start_marker: str, end_marker: str) -> str:
    values = [item.value for item in at.markdown]
    start = next(i for i, value in enumerate(values) if start_marker in value)
    end = next(i for i, value in enumerate(values) if i > start and end_marker in value)
    return "\n".join(values[start:end])


def test_signal_mode_first_screen_examples():
    at = _new_app()
    assert "Разбор сигнала" in [title.value for title in at.title]
    tabs = [tab.label for tab in at.tabs]
    assert "Пример: пропуск пика 800→1600 мс" in tabs
    assert "Пример: 600→1200 мс (проверка)" in tabs
    assert "Запись и настройки" in tabs

    markdown = "\n".join(item.value for item in at.markdown)
    assert "1 600 мс" in markdown
    assert "✕ отклонён" in markdown
    assert "1 200 мс" in markdown
    assert "? проверка" in markdown
    assert "insufficient_context" in markdown

    metrics = [(item.label, item.value) for item in at.metric]
    assert metrics[:5] == [
        ("Предложено RR", "3"),
        ("✓ Принято", "2"),
        ("? На проверку", "0"),
        ("✕ Отклонено", "1"),
        ("— Разрывы (отдельно)", "0"),
    ]
    assert metrics[5:10] == [
        ("Предложено RR", "1"),
        ("✓ Принято", "0"),
        ("? На проверку", "1"),
        ("✕ Отклонено", "0"),
        ("— Разрывы (отдельно)", "0"),
    ]
    assert len(at.get("plotly_chart")) >= 3
    captions = "\n".join(item.value for item in at.caption)
    assert "видимом участке" in captions


def test_signal_mode_first_screen_hint_and_decision_definitions(monkeypatch):
    from app import explanations

    for role in (None, "presentation"):
        if role is None:
            monkeypatch.delenv("VKR_ROLE", raising=False)
        else:
            monkeypatch.setenv("VKR_ROLE", role)
        at = _new_app()
        markdown = "\n".join(item.value for item in at.markdown)
        assert explanations.TOP_HINT in markdown
        assert "Детектор находит R-пики" in markdown
        assert "RR — время между соседними пиками" in markdown
        assert "Браковщик решает, можно ли использовать этот интервал" in markdown
        for label in ("accept", "reject", "review"):
            assert explanations.decision_badge(label) in markdown
        assert (
            "алгоритм воздержался от автоматического принятия или отклонения"
            in markdown
        )
        assert "это состояние интервала" in markdown
        assert "не запускает ручную разметку" in markdown
        # Подсказка одна в верхней части экрана, а не на каждой вкладке.
        assert markdown.count(explanations.TOP_HINT) == 1


def test_signal_mode_examples_compute_state_once(monkeypatch):
    from app import data_access

    calls: list[dict] = []
    original = data_access.compute_signal_state

    def counting(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(data_access, "compute_signal_state", counting)
    at = _new_app()
    assert not at.exception
    # Два примера первого экрана и блок «Запись и настройки» — по одному расчёту.
    assert len(calls) == 3


def test_signal_mode_threshold_keeps_peaks_and_noise():
    _require_record("x02")
    at = _new_app()
    at.button(key="quick_jump_x02").click().run()
    assert not at.exception
    at.selectbox(key="signal_noise_kind").set_value("motion").run()
    at.selectbox(key="signal_noise_variant").set_value("center").run()
    at.selectbox(key="signal_noise_level").set_value(0.55).run()
    at.number_input(key="signal_seed").set_value(42).run()
    assert not at.exception
    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception
    spec_low = _chart_spec(at)
    at.slider(key="signal_threshold").set_value(0.6).run()
    assert not at.exception
    spec_high = _chart_spec(at)

    for name in ("ЭКГ исходная", "ЭКГ изменённая", "Найденные пики (neurokit)"):
        low = _trace(spec_low, name)
        high = _trace(spec_high, name)
        assert low.get("x") == high.get("x")
        assert low.get("y") == high.get("y")
    rr_low = _trace(spec_low, "RR-интервалы (клик открывает признаки)")
    rr_high = _trace(spec_high, "RR-интервалы (клик открывает признаки)")
    assert rr_low.get("text") != rr_high.get("text")
    assert "✓" in rr_low.get("text", [])
    assert "?" in rr_high.get("text", [])


def test_signal_mode_quick_jumps_and_no_reference():
    _require_control_case("3346682_0003")
    _require_control_case("x30")
    _require_record("x02")
    _require_x02_tables()
    at = _new_app()
    at.button(key="quick_jump_3346682_0003").click().run()
    assert not at.exception
    assert at.selectbox(key="signal_detector").value == "xqrs"
    assert at.number_input(key="signal_start_s").value == pytest.approx(9.728)
    assert at.number_input(key="signal_end_s").value == pytest.approx(95.384)
    infos = "\n".join(item.value for item in at.info)
    assert "Эталон отсутствует" in infos
    assert "точность не показывается" in infos

    at.button(key="quick_jump_x30").click().run()
    assert not at.exception
    assert at.selectbox(key="signal_detector").value == "neurokit"
    assert at.number_input(key="signal_start_s").value == pytest.approx(31601.34)
    assert at.number_input(key="signal_end_s").value == pytest.approx(31657.46)

    at.button(key="quick_jump_x02").click().run()
    assert not at.exception
    text = (
        "\n".join(item.value for item in at.info)
        + "\n"
        + "\n".join(item.value for item in at.markdown)
    )
    assert "Вся запись x02" in text
    assert "39666" in text
    assert "36218" in text
    assert "3375" in text
    assert "73" in text


def test_signal_mode_quick_jump_resets_frozen_defaults():
    _require_record("x02")
    _require_control_case("x30")
    _require_frozen_config()
    at = _new_app()
    at.button(key="quick_jump_x02").click().run()
    at.selectbox(key="signal_detector").set_value("xqrs").run()
    at.selectbox(key="signal_noise_kind").set_value("motion").run()
    at.selectbox(key="signal_noise_variant").set_value("center").run()
    at.selectbox(key="signal_noise_level").set_value(0.55).run()
    at.number_input(key="signal_seed").set_value(42).run()
    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception

    at.button(key="quick_jump_x30").click().run()
    assert not at.exception
    assert at.slider(key="signal_threshold").value == pytest.approx(0.6)
    assert at.selectbox(key="signal_detector").value == "neurokit"
    assert at.selectbox(key="signal_noise_kind").value == "none"
    assert at.selectbox(key="signal_noise_variant").value == "control"
    assert at.selectbox(key="signal_noise_level").value == 0.25
    assert at.number_input(key="signal_seed").value == 20261219
    assert at.number_input(key="signal_start_s").value == pytest.approx(31601.34)
    assert at.number_input(key="signal_end_s").value == pytest.approx(31657.46)


def test_signal_mode_source_labels_synthetic():
    at = _new_app()
    captions = "\n".join(item.value for item in at.caption)
    assert "известные синтетические пики" in captions
    markdown = "\n".join(item.value for item in at.markdown)
    assert "851 (8.51 с" in markdown


def test_signal_mode_source_labels_x02():
    _require_record("x02")
    at = _new_app()
    at.button(key="quick_jump_x02").click().run()
    assert not at.exception
    captions = "\n".join(item.value for item in at.caption)
    assert "исходные детекции того же метода" in captions


def test_signal_mode_rr_detail_absolute_samples_and_legacy_reasons():
    _require_control_case("x30")
    at = _new_app()
    at.button(key="quick_jump_x30").click().run()
    assert not at.exception
    at.session_state["signal_selected_rr"] = 0
    at.run()
    assert not at.exception
    markdown = "\n".join(item.value for item in at.markdown)
    assert "плоский участок" in markdown
    assert "насыщение сигнала" in markdown
    details = [
        item.value
        for item in at.dataframe
        if "Признак" in item.value.columns
        and "flat_start" in set(item.value["Признак"])
    ]
    assert details
    rows = {row["Признак"]: row["Значение"] for _, row in details[-1].iterrows()}
    assert rows["flat_start"] == "3161802"
    assert rows["flat_end"] == "3165246"


def test_signal_mode_chart_clickmode_and_hover_badge():
    at = _new_app()
    spec = _chart_spec(at, 0)
    assert spec["layout"]["clickmode"] == "event+select"
    rr = _trace(spec, "RR-интервалы (клик открывает признаки)")
    badges = [item[3] for item in rr["customdata"]]
    assert "✕ отклонён" in badges
    assert "✓ принят" in badges


def _expected_v2_threshold():
    # В переносимой копии доступна конфигурация сравнения, но нет рабочего прогона.
    frozen = CODE_ROOT / "results/next/20261221-audit/frozen_config.json"
    return "0.60" if frozen.is_file() else "0.75"


def test_signal_mode_first_screen_chart_height_and_cards_order():
    """Первый экран 1366×768: график компактный, карточки сразу после навигации."""
    at = _new_app()
    spec = _chart_spec(at, 0)
    assert spec["layout"]["height"] <= 420
    assert spec["layout"]["margin"]["t"] <= 110
    assert spec["layout"]["legend"]["orientation"] == "h"
    assert spec["layout"]["legend"]["yref"] == "container"

    markdown = [item.value for item in at.markdown]
    nav_index = next(i for i, value in enumerate(markdown) if "RR 2 из 3" in value)
    v1_index = next(
        i for i, value in enumerate(markdown) if "v1 · По двум пикам" in value
    )
    v2_index = next(
        i for i, value in enumerate(markdown) if "v2 · По всему интервалу" in value
    )
    assert nav_index < v1_index < v2_index
    # Карточки несут решение, порог и основания в одном блоке.
    assert "✓ принят" in markdown[v1_index]
    assert "порог 0.65" in markdown[v1_index]
    assert "✕ отклонён" in markdown[v2_index]
    assert f"порог {_expected_v2_threshold()}" in markdown[v2_index]


def test_signal_mode_no_ppg_and_invalid_range():
    at = _new_app()
    at.selectbox(key="signal_group").set_value("synthetic:regular").run()
    assert not at.exception
    captions = "\n".join(item.value for item in at.caption)
    assert "PPG отсутствует" in captions
    at.number_input(key="signal_start_s").set_value(10.0).run()
    at.number_input(key="signal_end_s").set_value(5.0).run()
    assert not at.exception
    errors = "\n".join(item.value for item in at.error)
    assert "Некорректный участок времени" in errors


def test_signal_mode_control_case_3034224_0060_shows_saved_reject():
    _require_control_case("3034224_0060")
    at = _new_app()
    at.button(key="quick_jump_3034224_0060").click().run()
    assert not at.exception
    markdown = "\n".join(item.value for item in at.markdown)
    captions = "\n".join(item.value for item in at.caption)
    subheaders = "\n".join(item.value for item in at.subheader)
    assert "117.288" in markdown
    assert "отклонён" in markdown
    assert "117288.0 мс" in markdown
    assert "Свободный перерасчёт на выбранном участке" in subheaders
    assert "0.904" in captions


def test_signal_mode_fallback_source_labels_and_reset(monkeypatch, tmp_path):
    from app import data_access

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
    at = _new_app()
    captions = "\n".join(item.value for item in at.caption)
    warnings = "\n".join(item.value for item in at.warning)
    assert "configs/next.json" in captions
    assert "не зафиксированная" in captions
    assert "0.75" in captions
    assert "frozen_config.json" not in captions
    assert "configs/next.json" in warnings

    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception
    at.button(key="signal_reset").click().run()
    assert not at.exception
    assert at.slider(key="signal_threshold").value == pytest.approx(0.75)
    infos = "\n".join(item.value for item in at.info)
    assert "Восстановлены демонстрационные настройки" in infos
    assert "источник: configs/next.json" in infos
    assert "зафиксированные параметры" not in infos


def test_signal_mode_tampered_frozen_manifest_reports_source(monkeypatch, tmp_path):
    from app import data_access

    source = data_access.FROZEN_RUN_DIR
    if not (source / "frozen_config.json").exists():
        pytest.skip("нет замороженного прогона results/next/20261221-audit")
    target = tmp_path / "frozen-run"
    target.mkdir()
    for name in ("frozen_config.json", "frozen_params.json", "manifest.json"):
        shutil.copy2(source / name, target / name)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["frozen_selected"] = {
        **manifest["frozen_selected"],
        "threshold": 0.5,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    monkeypatch.setattr(
        data_access, "FROZEN_CONFIG_PATH", target / "frozen_config.json"
    )
    monkeypatch.setattr(
        data_access, "FROZEN_PARAMS_PATH", target / "frozen_params.json"
    )
    monkeypatch.setattr(data_access, "FROZEN_MANIFEST_PATH", target / "manifest.json")
    at = _new_app()
    warnings = "\n".join(item.value for item in at.warning)
    captions = "\n".join(item.value for item in at.caption)
    assert "Рабочая конфигурация не проверена" in warnings
    assert "configs/next.json" in warnings
    assert "не зафиксированная" in captions
    assert "frozen_config.json" not in captions


def test_signal_mode_corrupted_frozen_config_uses_builtin_source(monkeypatch, tmp_path):
    from app import data_access

    bad = tmp_path / "frozen_config.json"
    bad.write_text("{broken")
    monkeypatch.setattr(data_access, "FROZEN_CONFIG_PATH", bad)
    monkeypatch.setattr(data_access, "NEXT_CONFIG_PATH", tmp_path / "missing-next.json")
    at = _new_app()
    captions = "\n".join(item.value for item in at.caption)
    assert "встроенные значения" in captions
    assert "не зафиксированная" in captions
    assert "frozen_config.json" not in captions

    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception
    at.button(key="signal_reset").click().run()
    assert not at.exception
    assert at.slider(key="signal_threshold").value == pytest.approx(0.6)
    infos = "\n".join(item.value for item in at.info)
    assert "Восстановлены демонстрационные настройки" in infos
    assert "источник: встроенные значения" in infos
    assert "зафиксированные параметры" not in infos


def _decode_array(value):
    if isinstance(value, dict) and "bdata" in value:
        import base64

        import numpy as np

        return np.frombuffer(
            base64.b64decode(value["bdata"]), dtype=value.get("dtype", "f8")
        ).tolist()
    return value


def test_signal_mode_chart_excluded_peak_candidate_and_rr_customdata():
    at = _new_app()
    spec = _chart_spec(at, 0)
    excluded = _trace(spec, "Исключённый пик (убран из списка)")
    candidate = _trace(spec, "Кандидат v2 (внутренний пик)")
    assert _decode_array(excluded["x"]) == [8.5]
    assert _decode_array(candidate["x"]) == [8.51]
    assert _decode_array(candidate["y"])[0] > _decode_array(excluded["y"])[0]

    passed = _trace(spec, "Переданные пики (заданы в примере)")
    passed_x = _decode_array(passed["x"])
    assert 8.5 not in passed_x
    assert 8.51 not in passed_x

    rr = _trace(spec, "RR-интервалы (клик открывает признаки)")
    assert all(len(item) == 7 for item in rr["customdata"])
    assert all(item[5] == "rr" for item in rr["customdata"])
    # Индекс выбора остаётся 0-based, а номер для показа — с единицы.
    assert all(item[6] == item[2] + 1 for item in rr["customdata"])
    assert "✕ отклонён" in [item[3] for item in rr["customdata"]]
    assert "✓ принят" in [item[3] for item in rr["customdata"]]

    for trace in spec["data"]:
        if str(trace.get("name", "")).startswith("RR: "):
            assert trace.get("customdata") is None

    annotations = [
        item.get("text", "") for item in spec["layout"].get("annotations", [])
    ]
    joined = "\n".join(annotations)
    assert "850 (8.50 с)" in joined
    assert "851 (8.51 с)" in joined


def test_signal_mode_peak_legend_uses_peak_source():
    _require_control_case("3346682_0003")
    at = _new_app()
    at.button(key="quick_jump_3346682_0003").click().run()
    assert not at.exception
    spec = _chart_spec(at)
    names = [trace.get("name") for trace in spec.get("data", [])]
    assert "Сохранённый поток пиков (xqrs)" in names
    assert "Найденные пики (neurokit)" not in names


def test_signal_mode_chart_nan_gap_annotation(monkeypatch):
    import numpy as np

    from app import components, data_access

    spec = data_access.RecordSpec(
        id="mimic:test:nan-gap",
        kind="mimic",
        title="MIMIC: test / nan-gap",
        fs=100,
        n_samples=3000,
        channels=("ECG",),
        ecg_channel="ECG",
    )
    ecg = data_access._synthetic_full("regular", 100)[0][:, 0].copy()
    ecg[1000:1050] = np.nan
    monkeypatch.setattr(
        data_access, "load_signal_slice", lambda *args, **kwargs: ecg[:, None].copy()
    )
    state = data_access.compute_signal_state(
        spec,
        start_s=0.0,
        end_s=30.0,
        detector="neurokit",
        mode="v2_ecg",
        threshold=0.6,
        config=data_access.working_config(),
    )
    fig = components.build_signal_figure(state)
    annotations = [annotation.text for annotation in fig.layout.annotations]
    assert "пропуск данных" in annotations


def test_handle_rr_selection_ignores_non_rr_and_old_events(monkeypatch):
    from app import components

    fake_state: dict[str, object] = {}
    monkeypatch.setattr(components.st, "session_state", fake_state)

    rr_point = {"customdata": [770, 930, 1, "✕ отклонён", 1600.0, "rr"]}
    ecg_point = {"customdata": [850, 0]}
    peak_point = {"customdata": [850]}
    candidate_point = {"customdata": [851]}
    line_point = {}
    short_rr_point = {"customdata": [770, 930, 1, "✕ отклонён", 1600.0]}

    assert components._selected_from_points([rr_point]) == 1
    for point in (ecg_point, peak_point, candidate_point, line_point, short_rr_point):
        assert components._selected_from_points([point]) is None
        assert (
            components.handle_rr_selection(
                [point],
                key="chart",
                figure_key="fig1",
                current_index=0,
                count=3,
            )
            is None
        )

    assert (
        components.handle_rr_selection(
            [rr_point],
            key="chart",
            figure_key="fig1",
            current_index=0,
            count=3,
        )
        == 1
    )
    # Повторное старое событие после перерисовки не возвращает выбор.
    assert (
        components.handle_rr_selection(
            [rr_point],
            key="chart",
            figure_key="fig1",
            current_index=0,
            count=3,
        )
        is None
    )
    # Смена figure_key очищает подпись.
    assert (
        components.handle_rr_selection(
            [rr_point],
            key="chart",
            figure_key="fig2",
            current_index=0,
            count=3,
        )
        == 1
    )
    # Тот же индекс, что уже выбран, не меняет выбор.
    assert (
        components.handle_rr_selection(
            [rr_point],
            key="chart",
            figure_key="fig2",
            current_index=1,
            count=3,
        )
        is None
    )
    # Навигация/сброс очищают подпись.
    components.clear_rr_selection("chart")
    assert (
        components.handle_rr_selection(
            [rr_point],
            key="chart",
            figure_key="fig2",
            current_index=0,
            count=3,
        )
        == 1
    )
    # Индекс вне диапазона не выбирается.
    out_of_range = {"customdata": [770, 930, 5, "✕ отклонён", 1600.0, "rr"]}
    assert (
        components.handle_rr_selection(
            [out_of_range],
            key="chart",
            figure_key="fig3",
            current_index=0,
            count=3,
        )
        is None
    )


def test_feature_table_rows_zero_vs_none_and_offset():
    from app import components, intervals
    from vkr.structures import Decision, IntervalFeatures

    features = IntervalFeatures(
        start=0,
        end=80,
        duration_s=0.8,
        longest_equal_s=0.0,
        local_median_rr_s=None,
        neighbor_count=0,
        ppg_influenced=True,
        extra={
            "flat_start": 0,
            "flat_end": None,
            "internal_candidate_sample": 0,
            "extra_peak_sample": None,
            "saturation_duration_s": 0.0,
        },
    )
    record = intervals.make_interval_record(
        start=0,
        end=80,
        fs=100,
        decision_value=Decision(label="accept", reasons=(), score=0.8),
        features=features,
        reasons=(),
        score=0.8,
        ppg_influenced=False,
        version="v2",
    )
    rows = {row.name: row for row in components.feature_table_rows(record, 100, 1000)}
    assert rows["local_median_rr_s"].value == "нет оценки"
    assert rows["neighbor_count"].value == "0"
    assert rows["longest_equal_s"].value == "0.0000"
    assert rows["flat_start"].value == "1000"
    assert rows["flat_end"].value == "нет оценки"
    assert rows["internal_candidate_sample"].value == "1000"
    assert rows["extra_peak_sample"].value == "нет оценки"
    assert rows["saturation_duration_s"].value == "0.0000"
    assert rows["start"].value == "1000"
    assert rows["duration_s"].value == "0.8000"
    # ppg_influenced берётся из записи, а не из признаков.
    assert rows["ppg_influenced"].value == "нет"
    assert rows["score"].value == "0.8000"

    no_scores = {
        row.name: row
        for row in components.feature_table_rows(
            record, 100, 1000, include_scores=False
        )
    }
    assert "score" not in no_scores
    assert "legacy_score" not in no_scores
    assert "reasons" in no_scores


def test_blind_figure_functions_do_not_reference_signal_state_or_explanations():
    import inspect

    from app import components

    for name in ("build_blind_figure", "audit_blind_figure", "render_blind_chart"):
        source = inspect.getsource(getattr(components, name))
        assert "SignalState" not in source
        assert "IntervalRecord" not in source
        assert "explain_" not in source


def test_signal_mode_detector_change_resets_control_case_and_recomputes():
    _require_control_case("3346682_0003")
    at = _new_app()
    at.button(key="quick_jump_3346682_0003").click().run()
    assert not at.exception
    assert at.session_state["signal_control_case"] == "3346682_0003"
    spec_before = _chart_spec(at)
    names_before = [trace.get("name") for trace in spec_before.get("data", [])]
    assert "Сохранённый поток пиков (xqrs)" in names_before

    at.selectbox(key="signal_detector").set_value("neurokit").run()
    assert not at.exception
    assert at.session_state["signal_control_case"] is None
    infos = "\n".join(item.value for item in at.info)
    assert "Изменение: детектор" in infos
    assert "Контрольный случай сброшен" in infos
    assert "свободный расчёт" in infos
    markdown = "\n".join(item.value for item in at.markdown)
    assert "**Источник пиков:** Найденные пики (neurokit)" in markdown
    assert "Сохранённый поток пиков (xqrs)" not in markdown
    warnings = "\n".join(item.value for item in at.warning)
    assert "Недостаточно пиков для RR-интервалов" in warnings
    subheaders = "\n".join(item.value for item in at.subheader)
    assert "Свободный перерасчёт на выбранном участке" not in subheaders

    # На коротком окне neurokit находит пики, и легенда графика — новая детекция.
    at.number_input(key="signal_start_s").set_value(0.0)
    at.number_input(key="signal_end_s").set_value(30.0)
    at.run()
    assert not at.exception
    spec_after = _chart_spec(at)
    names_after = [trace.get("name") for trace in spec_after.get("data", [])]
    assert "Найденные пики (neurokit)" in names_after
    assert "Сохранённый поток пиков (xqrs)" not in names_after


def test_signal_mode_threshold_change_keeps_stream_noise_and_selected_pair():
    at = _new_app()
    at.selectbox(key="signal_group").set_value("synthetic:regular").run()
    assert not at.exception
    infos = "\n".join(item.value for item in at.info)
    assert "Запись изменена" in infos
    assert "контрольный случай сброшен" in infos
    at.selectbox(key="signal_noise_kind").set_value("motion").run()
    at.selectbox(key="signal_noise_variant").set_value("center").run()
    at.selectbox(key="signal_noise_level").set_value(0.55).run()
    at.number_input(key="signal_seed").set_value(42).run()
    assert not at.exception
    at.session_state["signal_selected_rr"] = 2
    at.run()
    assert not at.exception
    assert at.session_state["signal_selected_rr"] == 2
    spec_before = _chart_spec(at)
    markdown_before = "\n".join(item.value for item in at.markdown)
    assert "RR 3 из" in markdown_before

    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception
    assert at.session_state["signal_selected_rr"] == 2
    infos = "\n".join(item.value for item in at.info)
    assert "Изменение: порог" in infos
    assert "Поток пиков и выбранная пара сохранены" in infos
    spec_after = _chart_spec(at)
    for name in ("ЭКГ исходная", "ЭКГ изменённая", "Найденные пики (neurokit)"):
        before = _trace(spec_before, name)
        after = _trace(spec_after, name)
        assert before.get("x") == after.get("x")
        assert before.get("y") == after.get("y")
    markdown_after = "\n".join(item.value for item in at.markdown)
    assert "RR 3 из" in markdown_after


def test_signal_mode_new_window_does_not_inherit_index():
    at = _new_app()
    at.selectbox(key="signal_group").set_value("synthetic:regular").run()
    assert not at.exception
    at.session_state["signal_selected_rr"] = 5
    at.run()
    assert not at.exception
    assert at.session_state["signal_selected_rr"] == 5
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 6 из" in markdown

    at.number_input(key="signal_start_s").set_value(5.0).run()
    assert not at.exception
    assert at.session_state["signal_selected_rr"] == 0
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 1 из" in markdown


def test_signal_mode_navigation_changes_selected_rr_and_text():
    at = _new_app()
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 2 из 3" in markdown
    assert "1 600 мс" in markdown

    at.button(key="signal_example1_chart_prev").click().run()
    assert not at.exception
    assert at.session_state["signal_example1_rr"] == 0
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 1 из 3" in markdown
    example1 = _markdown_between(
        at, "Мы убрали один пик из списка", "Мы убрали средний пик из списка"
    )
    assert "✕ отклонён" not in example1
    assert "✓ принят" in example1

    at.selectbox(key="signal_example1_chart_rr_select").set_value(1).run()
    assert not at.exception
    assert at.session_state["signal_example1_rr"] == 1
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 2 из 3" in markdown
    example1 = _markdown_between(
        at, "Мы убрали один пик из списка", "Мы убрали средний пик из списка"
    )
    assert "✕ отклонён" in example1


def test_signal_mode_no_rejection_disables_threshold_and_hides_score():
    at = _new_app()
    at.selectbox(key="signal_mode").set_value("no_rejection").run()
    assert not at.exception
    assert at.slider(key="signal_threshold").disabled is True
    markdown = "\n".join(item.value for item in at.markdown)
    assert "Без браковки: все валидные пары проходят; порог отключён." in markdown
    assert "Фиктивный балл убран: score не показывается." in markdown
    feature_frames = [
        item.value for item in at.dataframe if "Признак" in item.value.columns
    ]
    assert feature_frames
    active_rows = set(feature_frames[-1]["Признак"])
    assert "score" not in active_rows
    assert "legacy_score" not in active_rows


def test_signal_mode_legacy_card_uses_slider_threshold_and_keeps_history():
    at = _new_app()
    at.selectbox(key="signal_mode").set_value("legacy").run()
    assert not at.exception
    at.slider(key="signal_threshold").set_value(0.4).run()
    assert not at.exception
    markdown = "\n".join(item.value for item in at.markdown)
    captions = "\n".join(item.value for item in at.caption)
    assert "**v1 (legacy), порог 0.40**" in markdown
    assert f"**v2_ecg, порог {_expected_v2_threshold()}**" in markdown
    assert "Карточка v1 отражает активный порог ползунка." in captions
    assert "Историческая сводка v1 (порог 0.65)" in captions


def test_signal_mode_ppg_modes_show_active_mode_without_third_card():
    at = _new_app()
    for mode, label in (
        ("v2_ppg", "v2 с пульсовой волной"),
        ("v2_auto", "v2 с автоматическим выбором PPG"),
    ):
        at.selectbox(key="signal_mode").set_value(mode).run()
        assert not at.exception
        markdown = "\n".join(item.value for item in at.markdown)
        captions = "\n".join(item.value for item in at.caption)
        assert f"**{label}:**" in markdown
        assert f"**Активный режим: {label}**" in markdown
        assert f"График и счётчики окрашены по режиму «{label}»." in captions
        # Третьей карточки решения нет: только v1 и v2 на каждой вкладке.
        assert markdown.count("**v1 · По двум пикам**") == 3
        assert markdown.count("**v2 · По всему интервалу**") == 3


def test_signal_mode_counters_label_uses_mode_name_not_decision():
    at = _new_app()
    captions = "\n".join(item.value for item in at.caption)
    assert "Режим: v2 по всей ЭКГ между пиками." in captions
    for decision in ("accept", "reject", "review"):
        assert f"Режим: {decision}" not in captions

    at.selectbox(key="signal_mode").set_value("legacy").run()
    assert not at.exception
    captions = "\n".join(item.value for item in at.caption)
    assert "Режим: v1 по двум пикам." in captions
    for decision in ("accept", "reject", "review"):
        assert f"Режим: {decision}" not in captions


def test_signal_mode_chart_caption_shown_for_examples_and_record():
    at = _new_app()
    v2_caption = "График и счётчики окрашены по режиму «v2 по всей ЭКГ между пиками»."
    captions = [item.value for item in at.caption]
    # Два примера и вкладка записи — по одной подписи на график.
    assert captions.count(v2_caption) == 3

    at.selectbox(key="signal_mode").set_value("legacy").run()
    assert not at.exception
    legacy_caption = "График и счётчики окрашены по режиму «v1 по двум пикам»."
    captions = [item.value for item in at.caption]
    assert captions.count(legacy_caption) == 1
    assert captions.count(v2_caption) == 2


def test_signal_mode_record_change_keeps_example_rr_selection():
    at = _new_app()
    at.button(key="signal_example1_chart_prev").click().run()
    assert not at.exception
    assert at.session_state["signal_example1_rr"] == 0

    at.selectbox(key="signal_group").set_value("synthetic:regular").run()
    assert not at.exception
    assert at.session_state["signal_example1_rr"] == 0
    markdown = "\n".join(item.value for item in at.markdown)
    assert "RR 1 из 3" in markdown


def test_comparison_uses_only_visible_pairs_in_chart_order():
    at = _new_app()
    comparisons = [t.value for t in at.dataframe if "v1 legacy" in t.value.columns]
    assert len(comparisons) == len(at.get("plotly_chart")) == 3
    for i, table in enumerate(comparisons):
        chart = _chart_spec(at, i)
        markers = _trace(chart, "RR-интервалы (клик открывает признаки)")["customdata"]
        assert list(table["№"]) == [rr[6] for rr in markers]
        assert list(table["RR, мс"]) == pytest.approx([rr[4] for rr in markers])
        assert list(table["v2_ecg"]) == [rr[3] for rr in markers]


def test_x02_noise_demo_keeps_machine_annotations_separate_from_removed_peaks():
    _require_record("x02")
    _require_frozen_config()
    at = _new_app()
    at.button(key="quick_jump_x02").click().run()
    at.number_input(key="signal_end_s").set_value(120.0).run()
    at.number_input(key="signal_start_s").set_value(90.0).run()
    at.number_input(key="signal_seed").set_value(42).run()
    for level, counts in [
        (None, [37, 37, 0, 0]),
        (0.25, [37, 33, 4, 0]),
        (0.55, [37, 23, 14, 0]),
        (0.85, [37, 0, 35, 2]),
    ]:
        if level is not None:
            at.selectbox(key="signal_noise_kind").set_value("weak").run()
            at.selectbox(key="signal_noise_variant").set_value("attenuation").run()
            at.selectbox(key="signal_noise_level").set_value(level).run()
        assert not at.exception
        assert [int(m.value) for m in at.metric][10:14] == counts
        traces = _chart_spec(at)["data"]
        assert any("Машинные метки" in trace["name"] for trace in traces)
        assert not any("Исключённый пик" in trace["name"] for trace in traces)


def test_rr_prev_next_ignore_repeated_chart_selection(monkeypatch):
    from app import components

    at = _new_app()
    draw = components.render_signal_chart
    key = "signal_example1_chart"
    rr = _trace(_chart_spec(at, 0), "RR-интервалы (клик открывает признаки)")
    event = [{"customdata": rr["customdata"][0]}]

    def repeated_event(*args, **kwargs):
        points = draw(*args, **kwargs)
        return event if kwargs["key"] == key else points

    monkeypatch.setattr(components, "render_signal_chart", repeated_event)
    at.run()
    assert at.session_state["signal_example1_rr"] == 0
    at.button(key=f"{key}_next").click().run()
    assert not at.exception
    assert at.session_state["signal_example1_rr"] == 1
    at.selectbox(key=f"{key}_rr_select").set_value(2).run()
    assert at.session_state["signal_example1_rr"] == 2


def test_threshold_caption_describes_only_selected_rule():
    at = _new_app()
    at.slider(key="signal_threshold").set_value(0.95).run()
    assert not at.exception
    captions = [item.value for item in at.caption if "Порядок порогов" in item.value]
    assert "принятия 0.95" in captions[-1]
    at.selectbox(key="signal_mode").set_value("no_rejection").run()
    assert not at.exception
    active = [item.value for item in at.caption if "Активный режим" in item.value]
    assert "0.95" not in active[-1]
    assert not any("Активный порог: 0.95" in item.value for item in at.caption)
