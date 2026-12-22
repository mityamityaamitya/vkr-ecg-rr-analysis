"""Чистые пояснения к решениям браковщика RR без Streamlit и Plotly.

Модуль не импортирует ``app.data_access``, ``app.components`` и
``app.signal_mode``: на вход приходят готовые записи ``app.intervals`` и
параметры порогов, на выходе — короткие русские выводы и численные основания.
Правила берутся из ядра ``vkr.decision``: ``HARD_REASONS``, ``REVIEW_REASONS``,
``BORDERLINE_REASON``, ``INSUFFICIENT_CONTEXT``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.intervals import IntervalRecord
from vkr.decision import (
    BORDERLINE_REASON,
    HARD_REASONS,
    INSUFFICIENT_CONTEXT,
    REVIEW_REASONS,
)

# ---------------------------------------------------------------------------
# Словарь кодов причин и форматирование
# ---------------------------------------------------------------------------

REASON_TEXT: dict[str, str] = {
    # Жёсткие причины v2 (HARD_REASONS).
    "flat": "плоский участок",
    "near_constant": "почти постоянный участок",
    "low_variability": "низкая вариабельность",
    "saturation": "насыщение сигнала",
    "internal_candidate": "внутри интервала найден сильный кандидат-пик",
    "extra_peak": "лишний пик",
    # Сомнительные причины v2 (REVIEW_REASONS).
    "near_double_rr": "RR почти вдвое длиннее локальной медианы",
    "detector_disagreement": "второй детектор видит пик внутри интервала",
    "neighbor_deficit": "мало соседних RR для локальной оценки",
    "short_pair_sum": "пара коротких RR",
    "ppg_inconsistent": "PPG не согласована с ЭКГ",
    "ppg_missed_pulse": "PPG пропустила пульс",
    "edge_peak": "пик у края участка",
    "weak_internal_candidate": "внутри интервала найден слабый кандидат-пик",
    "low_shape_score": "низкое сходство с шаблоном комплекса",
    "insufficient_context": "недостаточно контекста для оценки",
    "borderline_score": "пограничный балл",
    # Legacy-коды v1.
    "template": "низкое сходство с шаблоном",
    "roughness": "высокая локальная ВЧ-составляющая",
    "amplitude": "аномальная амплитуда комплекса",
    "too_few_beats": "слишком мало комплексов для шаблона",
    "incomplete": "пик у края или неполный комплекс",
    "pulse_delay": "задержка пульса PPG",
    # Служебные коды.
    "no_rejection": "без браковки",
    "gap": "разрыв: пара не образует RR",
    "long_rr": "длинный RR",
    "ppg_alert": "тревога по PPG",
    "ppg_reason": "причина по PPG",
    "ppg_sign": "знак PPG",
    "ppg_delay": "задержка PPG",
    "ppg_quality": "качество PPG",
    "ppg_missing": "PPG отсутствует",
    "ppg_low_quality": "низкое качество PPG",
    "ppg_delay_outlier": "выброс задержки PPG",
    "ppg_mismatch": "несоответствие PPG",
    "ppg_consistent": "PPG согласована",
    # Значения extra["ppg_reason"] из vkr.ppg.
    "not_requested": "PPG не запрашивалась",
    "ppg_ok_false": "канал PPG непригоден по проверке качества",
    "missing": "канал PPG отсутствует",
    "band": "полоса фильтра PPG неприменима",
    "nan": "в PPG есть нечисловые отсчёты",
    "few_pulses": "в PPG слишком мало импульсов",
    "few_delays": "в PPG слишком мало задержек",
    "few_assigned": "в PPG слишком мало сопоставленных импульсов",
    "ok": "PPG пригодна",
    "unreliable": "PPG ненадёжна",
}

# Совместимое имя для components.py.
REASON_RU = REASON_TEXT

DECISION_SYMBOLS: dict[str, str] = {
    "accept": "✓",
    "review": "?",
    "reject": "✕",
    "gap": "—",
}
DECISION_SYMBOL = DECISION_SYMBOLS
DECISION_TEXT: dict[str, str] = {
    "accept": "принят",
    "review": "проверка",
    "reject": "отклонён",
    "gap": "разрыв",
}

MODE_LABELS: dict[str, str] = {
    "no_rejection": "Без браковки",
    "legacy": "v1 по двум пикам",
    "v2_ecg": "v2 по всей ЭКГ между пиками",
    "v2_ppg": "v2 с пульсовой волной",
    "v2_auto": "v2 с автоматическим выбором PPG",
}
MODE_TITLES: dict[str, str] = {
    "no_rejection": "no_rejection · Без браковки",
    "legacy": "legacy · v1 по двум пикам",
    "v2_ecg": "v2_ecg · v2 по всей ЭКГ между пиками",
    "v2_ppg": "v2_ppg · v2 с пульсовой волной",
    "v2_auto": "v2_auto · v2 с автоматическим выбором PPG",
}

ORIGIN_TEXT = (
    "Итоговый балл v2 — минимум оценок качества сигнала, ритма, внутреннего "
    "кандидата, лишнего пика, пульсовой волны, формы краёв и близости к границе. "
    "Это балл алгоритма, без вероятностного смысла. Отсутствующие компоненты "
    "не восстанавливаются по догадке."
)
V1_ORIGIN_TEXT = (
    "Оценка каждого края учитывает сходство с шаблоном, гладкость и амплитуду. "
    "Итог v1 — меньший из баллов двух краёв, сравнённый с порогом."
)
NO_REJECTION_ORIGIN_TEXT = (
    "Без браковки: порог отключён, все валидные пары проходят, разрывы "
    "исключены, фиктивный балл не показывается."
)

TOP_HINT = (
    "Детектор находит R-пики. RR — время между соседними пиками. "
    "Браковщик решает, можно ли использовать этот интервал."
)

DECISION_DEFINITIONS: dict[str, str] = {
    "accept": "интервал можно использовать",
    "reject": "интервал использовать нельзя",
    "review": (
        "алгоритм воздержался от автоматического принятия или отклонения; "
        "это состояние интервала, оно не запускает ручную разметку"
    ),
}

DECISION_ORDER: tuple[str, ...] = ("accept", "reject", "review")

HARD_PRIORITY: tuple[str, ...] = (
    "internal_candidate",
    "flat",
    "near_constant",
    "low_variability",
    "saturation",
    "extra_peak",
)
REVIEW_PRIORITY: tuple[str, ...] = (
    "insufficient_context",
    "ppg_inconsistent",
    "ppg_missed_pulse",
    "detector_disagreement",
    "near_double_rr",
    "neighbor_deficit",
    "short_pair_sum",
    "edge_peak",
    "weak_internal_candidate",
    "low_shape_score",
)


def reason_text(code: str) -> str:
    """Русский текст кода причины; неизвестный код остаётся с самим кодом."""
    if not code:
        return "причина не указана"
    if code in REASON_TEXT:
        return REASON_TEXT[code]
    side = ""
    rest = code
    if code.startswith("left_"):
        side = "левый пик: "
        rest = code[len("left_") :]
    elif code.startswith("right_"):
        side = "правый пик: "
        rest = code[len("right_") :]
    suffix = ""
    if "+pulse_delay" in rest:
        rest, _, _ = rest.partition("+pulse_delay")
        suffix = f"; {REASON_TEXT['pulse_delay']}"
    if rest in REASON_TEXT:
        return f"{side}{REASON_TEXT[rest]}{suffix}"
    return f"Причина {code}"


def decision_symbol(label: str) -> str:
    return DECISION_SYMBOLS.get(label, "—")


def decision_text(label: str) -> str:
    return DECISION_TEXT.get(label, "разрыв")


def decision_badge(label: str) -> str:
    return f"{decision_symbol(label)} {decision_text(label)}"


def decision_definitions() -> tuple[tuple[str, str, str], ...]:
    """Три решения: метка, значок с текстом и простое определение."""
    return tuple(
        (label, decision_badge(label), DECISION_DEFINITIONS[label])
        for label in DECISION_ORDER
    )


def format_threshold(value: float | None) -> str:
    """Порог в едином стиле интерфейса: два знака после точки."""
    if value is None:
        return "—"
    return f"{float(value):.2f}"


def format_score(value: float | None) -> str:
    """Балл: ``None`` — «нет оценки», иначе четыре знака после точки."""
    if value is None:
        return "нет оценки"
    try:
        number = float(value)
    except TypeError, ValueError:
        return "нет оценки"
    if number != number or number in (float("inf"), float("-inf")):
        return "нет оценки"
    return f"{number:.4f}"


def format_ms(seconds: float | None) -> str:
    """Длительность в миллисекундах с пробелом между разрядами."""
    if seconds is None:
        return "нет оценки"
    try:
        ms = int(round(float(seconds) * 1000.0))
    except TypeError, ValueError:
        return "нет оценки"
    return f"{ms:,}".replace(",", " ") + " мс"


def format_value(value: Any) -> str:
    """Значение признака: ``None`` — «нет оценки», bool — «да/нет»."""
    if value is None:
        return "нет оценки"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return "нет оценки"
        return f"{value:.4f}"
    return str(value)


def _canonical_mode(mode: str) -> str:
    canonical = "v2_auto" if mode == "v2" else str(mode)
    if canonical not in MODE_LABELS:
        raise ValueError(f"Неизвестный режим браковщика: {mode}")
    return canonical


def _score_origin_note(score: float | None) -> str | None:
    if score is None:
        return "Балл не вычислен (нет оценки): это не то же самое, что 0.0."
    if float(score) == 0.0:
        return "Балл равен 0.0000: это реальная нулевая оценка, а не отсутствие оценки."
    return None


def _comparison_score_text(score: float, thresholds: Sequence[float]) -> str:
    """Текст балла для сравнения; у самой границы добавляет точность."""
    for threshold in thresholds:
        if abs(float(score) - float(threshold)) < 5e-5:
            return f"{float(score):.6f}"
    return format_score(score)


def _feature_facts(record: IntervalRecord, reasons: Sequence[str]) -> tuple[str, ...]:
    """Численные факты признаков, уместные для перечисленных причин."""
    features = record.features
    if features is None:
        return ()
    extra = features.extra or {}
    rs = set(reasons)
    facts: list[str] = []
    if features.local_median_rr_s is not None:
        facts.append(f"Локальная медиана RR: {format_ms(features.local_median_rr_s)}.")
    if features.rr_ratio_to_median is not None:
        facts.append(
            f"Отношение RR к медиане: {format_value(features.rr_ratio_to_median)}."
        )
    if "neighbor_deficit" in rs and features.neighbor_count is not None:
        facts.append(f"Соседних RR: {features.neighbor_count}.")
    if "flat" in rs and features.longest_equal_s > 0:
        facts.append(f"Длина плоского участка: {format_ms(features.longest_equal_s)}.")
    if "near_constant" in rs and features.longest_near_constant_s > 0:
        facts.append(
            "Длина почти постоянного участка: "
            f"{format_ms(features.longest_near_constant_s)}."
        )
    if "low_variability" in rs and features.low_variability_s > 0:
        facts.append(
            "Длина участка низкой вариабельности: "
            f"{format_ms(features.low_variability_s)}."
        )
    if "saturation" in rs and features.saturation_fraction > 0:
        facts.append(f"Доля насыщения: {format_value(features.saturation_fraction)}.")
    if "short_pair_sum" in rs and features.short_pair_sum_s is not None:
        facts.append(f"Сумма пары коротких RR: {format_ms(features.short_pair_sum_s)}.")
    if "detector_disagreement" in rs and features.detector_disagreement:
        facts.append("Второй детектор видит пик внутри интервала.")
    if "internal_candidate" in rs or "weak_internal_candidate" in rs:
        if features.internal_candidates:
            facts.append(
                f"Сильных внутренних кандидатов: {features.internal_candidates}."
            )
        if extra.get("internal_candidate_sample") is not None:
            facts.append(
                "Внутренний кандидат: отсчёт "
                f"{int(extra['internal_candidate_sample'])} от начала загрузки."
            )
        if extra.get("internal_candidate_score") is not None:
            facts.append(
                "Оценка внутреннего кандидата: "
                f"{format_score(float(extra['internal_candidate_score']))}."
            )
        if extra.get("weak_internal_candidates"):
            facts.append(
                f"Слабых внутренних кандидатов: "
                f"{int(extra['weak_internal_candidates'])}."
            )
    if "extra_peak" in rs:
        if extra.get("extra_peak_sample") is not None:
            facts.append(
                f"Лишний пик: отсчёт {int(extra['extra_peak_sample'])} от начала загрузки."
            )
        if extra.get("extra_peak_score") is not None:
            facts.append(
                f"Оценка лишнего пика: "
                f"{format_score(float(extra['extra_peak_score']))}."
            )
    if "ppg_inconsistent" in rs and features.ppg_consistent is False:
        facts.append("PPG не согласована с ЭКГ.")
    if "ppg_missed_pulse" in rs and extra.get("ppg_missed_pulse"):
        facts.append("PPG пропустила пульс.")
    if "edge_peak" in rs and extra.get("edge_peak"):
        facts.append("Пик у края участка.")
    if "low_shape_score" in rs and record.legacy_score is not None:
        facts.append(f"Оценка формы (legacy): {format_score(record.legacy_score)}.")
    return tuple(facts)


# ---------------------------------------------------------------------------
# v2: объяснение по Decision.label и причинам
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V2Explanation:
    label: str
    headline: str
    grounds: tuple[str, ...]
    deciding: str
    deciding_reason: str | None
    comparison: str | None
    score_text: str
    components_note: str


def _comparison_text(
    score: float,
    accept_threshold: float,
    reject_threshold: float,
) -> str:
    score_text = _comparison_score_text(score, (reject_threshold, accept_threshold))
    if score < reject_threshold:
        return (
            f"Балл {score_text} ниже порога отклонения "
            f"{format_threshold(reject_threshold)} → отклонён."
        )
    if score < accept_threshold:
        return (
            f"Балл {score_text} не ниже порога отклонения "
            f"{format_threshold(reject_threshold)}, но ниже порога принятия "
            f"{format_threshold(accept_threshold)} → на проверку."
        )
    if reject_threshold > accept_threshold:
        return (
            f"Балл {score_text} не ниже порога отклонения "
            f"{format_threshold(reject_threshold)} и не ниже порога принятия "
            f"{format_threshold(accept_threshold)} → принят."
        )
    return (
        f"Балл {score_text} не ниже порога принятия "
        f"{format_threshold(accept_threshold)} → принят."
    )


def explain_v2(
    record: IntervalRecord,
    *,
    accept_threshold: float,
    reject_threshold: float,
) -> V2Explanation:
    """Объяснить решение v2 по ``Decision.label``, причинам и порогам."""
    label = record.label
    score_text = format_score(record.score)
    if record.gap or record.decision is None:
        return V2Explanation(
            label="gap",
            headline="Разрыв: пара не образует RR-интервал.",
            grounds=("gap — разрыв: пара не образует RR",),
            deciding="none",
            deciding_reason="gap",
            comparison=None,
            score_text="нет оценки",
            components_note="",
        )
    reasons = tuple(record.reasons)
    hard_present = [code for code in HARD_PRIORITY if code in reasons]
    review_present = [
        code
        for code in REVIEW_PRIORITY
        if code in reasons and code in REVIEW_REASONS and code != BORDERLINE_REASON
    ]

    # Приоритет 1: прямое жёсткое основание отклонения.
    if label == "reject" and hard_present:
        code = hard_present[0]
        grounds: list[str] = [
            f"Прямое основание: {reason_text(code)} (`{code}`).",
            "Жёсткая причина не зависит от порога: смена порога может ничего "
            "не изменить.",
        ]
        if "near_double_rr" in reasons:
            grounds.append(
                "RR почти вдвое длиннее локальной медианы, но сама длина ещё "
                f"не доказывает пропуск: решающий признак — {reason_text(code)}."
            )
        grounds.extend(_feature_facts(record, reasons))
        score_note = _score_origin_note(record.score)
        if score_note:
            grounds.append(score_note)
        for reason in reasons:
            if reason == code or reason == "near_double_rr":
                continue
            grounds.append(f"Дополнительно: {reason_text(reason)} (`{reason}`).")
        return V2Explanation(
            label=label,
            headline=f"Отклонён: {reason_text(code)}.",
            grounds=tuple(grounds),
            deciding="hard",
            deciding_reason=code,
            comparison=None,
            score_text=score_text,
            components_note=ORIGIN_TEXT,
        )

    # Приоритет 2: сомнительный признак отправляет на проверку до балла.
    if review_present:
        code = review_present[0]
        grounds = [
            f"Сомнительный признак: {reason_text(reason)} (`{reason}`)."
            for reason in review_present
        ]
        grounds.append("Проверка назначена до сравнения балла с порогами.")
        score_note = _score_origin_note(record.score)
        if score_note:
            grounds.append(score_note)
        if record.score is not None:
            grounds.append(
                f"Балл {format_score(record.score)} не сравнивался с порогами: "
                "решение принято по сомнительному признаку."
            )
        if INSUFFICIENT_CONTEXT in reasons:
            grounds.append("Недостаточно контекста для оценки: балл не вычислен.")
        grounds.extend(_feature_facts(record, reasons))
        return V2Explanation(
            label=label,
            headline=(
                f"Отправлено на проверку до сравнения балла: {reason_text(code)}."
            ),
            grounds=tuple(grounds),
            deciding="review",
            deciding_reason=code,
            comparison=None,
            score_text=score_text,
            components_note=ORIGIN_TEXT,
        )

    # Приоритет 3: итог определён сравнением балла с порогами.
    score = record.score
    if score is None:
        return V2Explanation(
            label=label,
            headline="На проверку: балл не вычислен (нет оценки).",
            grounds=("Балл не вычислен (нет оценки): это не то же самое, что 0.0.",),
            deciding="none",
            deciding_reason=None,
            comparison="Балл не вычислен (нет оценки).",
            score_text=score_text,
            components_note=ORIGIN_TEXT,
        )
    comparison = _comparison_text(
        float(score), float(accept_threshold), float(reject_threshold)
    )
    comparison_score = _comparison_score_text(
        float(score), (reject_threshold, accept_threshold)
    )
    if label == "accept":
        headline = (
            f"Принят по баллу: {comparison_score} не ниже порога принятия "
            f"{format_threshold(accept_threshold)}."
        )
    elif label == "review":
        headline = (
            f"На проверку по баллу: {comparison_score} ниже порога принятия "
            f"{format_threshold(accept_threshold)}."
        )
    elif label == "reject":
        headline = (
            f"Отклонён по баллу: {comparison_score} ниже порога отклонения "
            f"{format_threshold(reject_threshold)}."
        )
    else:
        headline = f"Решение по баллу: {label}."
    grounds = [
        comparison,
        "Порядок проверок: сначала порог отклонения "
        f"{format_threshold(reject_threshold)}, затем порог принятия "
        f"{format_threshold(accept_threshold)}.",
    ]
    if float(reject_threshold) > float(accept_threshold):
        grounds.append(
            "Порог отклонения выше порога принятия: проверка нижнего порога "
            "выполняется первой."
        )
    if BORDERLINE_REASON in reasons:
        grounds.append("Причина `borderline_score`: балл попал между порогами.")
    score_note = _score_origin_note(record.score)
    if score_note:
        grounds.append(score_note)
    grounds.extend(_feature_facts(record, reasons))
    return V2Explanation(
        label=label,
        headline=headline,
        grounds=tuple(grounds),
        deciding="score",
        deciding_reason=BORDERLINE_REASON if BORDERLINE_REASON in reasons else None,
        comparison=comparison,
        score_text=score_text,
        components_note=ORIGIN_TEXT,
    )


# ---------------------------------------------------------------------------
# v1: объяснение по двум краям пары
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V1Explanation:
    label: str
    headline: str
    grounds: tuple[str, ...]
    left_score: float | None
    right_score: float | None
    min_score: float | None
    threshold: float
    deciding_side: str | None
    score_text: str
    reasons: tuple[str, ...]


def explain_v1(record: IntervalRecord, *, threshold: float) -> V1Explanation:
    """Объяснить решение v1 по баллам левого и правого краёв."""
    threshold = float(threshold)
    if record.gap or record.decision is None:
        return V1Explanation(
            label="gap",
            headline="Разрыв: пара не образует RR-интервал.",
            grounds=("gap — разрыв: пара не образует RR",),
            left_score=None,
            right_score=None,
            min_score=None,
            threshold=threshold,
            deciding_side=None,
            score_text="нет оценки",
            reasons=("gap",),
        )
    left, right = record.legacy_scores_pair
    pair_reasons = tuple(item for item in record.legacy_reasons_pair if item)
    has_pair = bool(pair_reasons) or (float(left) != 0.0 or float(right) != 0.0)
    if has_pair:
        left_score: float | None = float(left)
        right_score: float | None = float(right)
        min_score: float | None = min(left_score, right_score)
        if left_score < right_score:
            deciding_side: str | None = "left"
        elif right_score < left_score:
            deciding_side = "right"
        else:
            deciding_side = None
    else:
        left_score = None
        right_score = None
        min_score = record.legacy_score
        deciding_side = None
    # Решение принято в ядре. Здесь только показываем его основания.
    label = record.label
    reasons: list[str] = []
    for item in pair_reasons:
        if item not in reasons:
            reasons.append(item)
    if record.version == "legacy":
        for item in record.reasons:
            if item and item not in reasons:
                reasons.append(item)
    grounds: list[str] = []
    if has_pair:
        left_text, right_text = format_score(left_score), format_score(right_score)
        if left_text == right_text and deciding_side is not None:
            left_text, right_text = f"{left_score:.8f}", f"{right_score:.8f}"
        grounds.append(f"Левый пик: {left_text}; правый пик: {right_text}.")
        if deciding_side is None:
            grounds.append("Оценки краёв равны: худшая сторона не выбирается.")
        else:
            side_text = "левый" if deciding_side == "left" else "правый"
            grounds.append(
                f"Меньший балл: {left_text if deciding_side == 'left' else right_text} ({side_text} пик)."
            )
    else:
        grounds.append(f"Балл: {format_score(min_score)}.")
    grounds.append(f"Порог v1: {format_threshold(threshold)}.")
    for item in reasons:
        grounds.append(f"{item} — {reason_text(item)}.")
    if "too_few_beats" in reasons:
        grounds.append(
            "Нулевой балл получен из-за нехватки комплексов для шаблона "
            "(too_few_beats): оценка формы не вычислялась."
        )
    if "incomplete" in reasons:
        grounds.append(
            "Пик у края или неполный комплекс (incomplete): оценка формы "
            "не вычислялась."
        )
    score_note = _score_origin_note(min_score)
    if score_note:
        grounds.append(score_note)
    if label == "accept":
        headline = (
            f"Принят: меньший балл {format_score(min_score)} не ниже порога "
            f"{format_threshold(threshold)}."
        )
    elif label == "reject":
        headline = (
            f"Отклонён: меньший балл {format_score(min_score)} ниже порога "
            f"{format_threshold(threshold)}."
        )
    else:
        headline = "На проверку: балл не вычислен (нет оценки)."
    return V1Explanation(
        label=label,
        headline=headline,
        grounds=tuple(grounds),
        left_score=left_score,
        right_score=right_score,
        min_score=min_score,
        threshold=threshold,
        deciding_side=deciding_side,
        score_text=format_score(min_score),
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# PPG
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PpgExplanation:
    mode: str
    requested: bool
    available: bool
    influenced: bool
    headline: str
    grounds: tuple[str, ...]
    ppg_reason: str | None
    ppg_reason_text: str | None
    baseline_label: str | None
    label: str


def explain_ppg(
    record: IntervalRecord,
    *,
    mode: str,
    ecg_record: IntervalRecord | None = None,
) -> PpgExplanation:
    """Объяснить роль пульсовой волны в выбранном режиме."""
    canonical = _canonical_mode(mode)
    features = record.features
    extra = features.extra if features is not None else {}
    raw_reason = extra.get("ppg_reason") if extra else None
    ppg_reason = str(raw_reason) if raw_reason not in (None, "") else None
    ppg_reason_text = reason_text(ppg_reason) if ppg_reason else None
    ppg_consistent = features.ppg_consistent if features is not None else None
    ppg_missed = bool(extra.get("ppg_missed_pulse")) if extra else False
    # Приоритет у подписи, посчитанной при текущем пороге ползунка
    # (record.ppg_baseline_label). ecg_record — запись карточки v2_ecg из
    # signal_state.v2_records, она посчитана при конфигурационном пороге 0.60,
    # поэтому годится только как откат, когда подписи нет.
    baseline_label = (
        record.ppg_baseline_label
        if record.ppg_baseline_label is not None
        else (str(ecg_record.label) if ecg_record is not None else None)
    )
    label = record.label
    requested = bool(record.ppg_requested)
    available = bool(record.ppg_available)
    influenced = bool(record.ppg_influenced)

    if canonical not in ("v2_ppg", "v2_auto"):
        return PpgExplanation(
            mode=canonical,
            requested=requested,
            available=available,
            influenced=influenced,
            headline="Пульсовая волна не запрашивалась: решение получено по ЭКГ.",
            grounds=("Режим не запрашивает PPG.",),
            ppg_reason=ppg_reason,
            ppg_reason_text=ppg_reason_text,
            baseline_label=baseline_label,
            label=label,
        )

    auto_note = (
        "В режиме v2_auto пульсовая волна запрашивается только после проверки "
        "качества канала."
    )
    if not requested:
        grounds: list[str] = []
        if canonical == "v2_auto":
            grounds.append(auto_note)
            grounds.append(
                "Проверка качества не пройдена или канал отсутствует: решение "
                "получено по ЭКГ."
            )
            headline = (
                "Пульсовая волна не запрошена: в режиме v2_auto канал "
                "запрашивается только после проверки качества; решение "
                "получено по ЭКГ."
            )
        else:
            grounds.append("Пульсовая волна не запрашивалась: решение получено по ЭКГ.")
            headline = "Пульсовая волна не запрашивалась: решение получено по ЭКГ."
        if ppg_reason_text:
            grounds.append(f"Состояние канала PPG: {ppg_reason_text} (`{ppg_reason}`).")
        return PpgExplanation(
            mode=canonical,
            requested=requested,
            available=available,
            influenced=influenced,
            headline=headline,
            grounds=tuple(grounds),
            ppg_reason=ppg_reason,
            ppg_reason_text=ppg_reason_text,
            baseline_label=baseline_label,
            label=label,
        )

    if not available:
        grounds = ["Канал PPG отсутствует или не прошёл проверку качества."]
        if ppg_reason_text:
            grounds.append(f"Состояние канала PPG: {ppg_reason_text} (`{ppg_reason}`).")
        if ppg_reason == "ppg_ok_false":
            grounds.append("Проверка качества канала не пройдена.")
        if ppg_reason == "missing":
            grounds.append("Канал PPG отсутствует в записи.")
        if canonical == "v2_auto":
            grounds.append(auto_note)
        return PpgExplanation(
            mode=canonical,
            requested=requested,
            available=available,
            influenced=influenced,
            headline=(
                "Пульсовая волна запрошена, но канал отсутствует или непригоден: "
                "решение получено по ЭКГ."
            ),
            grounds=tuple(grounds),
            ppg_reason=ppg_reason,
            ppg_reason_text=ppg_reason_text,
            baseline_label=baseline_label,
            label=label,
        )

    if not influenced:
        grounds = [
            "Итог по ЭКГ (v2_ecg, тот же порог): "
            f"{baseline_label or '—'}; итог с PPG: {label}."
        ]
        if ppg_consistent is True:
            grounds.append("PPG согласована с ЭКГ.")
        if ppg_consistent is False:
            grounds.append("PPG не согласована с ЭКГ, но итоговая метка не изменилась.")
        if ppg_missed:
            grounds.append("PPG пропустила пульс, но итоговая метка не изменилась.")
        if ppg_reason_text:
            grounds.append(f"Состояние канала PPG: {ppg_reason_text} (`{ppg_reason}`).")
        if canonical == "v2_auto":
            grounds.append(auto_note)
        return PpgExplanation(
            mode=canonical,
            requested=requested,
            available=available,
            influenced=influenced,
            headline=(
                "Пульсовая волна пригодна, но итог не изменился относительно "
                "ЭКГ с тем же порогом."
            ),
            grounds=tuple(grounds),
            ppg_reason=ppg_reason,
            ppg_reason_text=ppg_reason_text,
            baseline_label=baseline_label,
            label=label,
        )

    grounds = [
        f"Без PPG (v2_ecg, тот же порог): {baseline_label or '—'}; с PPG: {label}."
    ]
    if ppg_consistent is False:
        grounds.append("PPG не согласована с ЭКГ.")
    if ppg_missed:
        grounds.append("PPG пропустила пульс.")
    if ppg_reason_text:
        grounds.append(f"Состояние канала PPG: {ppg_reason_text} (`{ppg_reason}`).")
    if canonical == "v2_auto":
        grounds.append(auto_note)
    return PpgExplanation(
        mode=canonical,
        requested=requested,
        available=available,
        influenced=influenced,
        headline=(
            "Пульсовая волна пригодна и изменила итог: "
            f"{baseline_label or '—'} → {label}."
        ),
        grounds=tuple(grounds),
        ppg_reason=ppg_reason,
        ppg_reason_text=ppg_reason_text,
        baseline_label=baseline_label,
        label=label,
    )


# ---------------------------------------------------------------------------
# Режимы
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModeExplanation:
    mode: str
    label: str
    threshold_enabled: bool
    threshold: float | None
    headline: str
    grounds: tuple[str, ...]
    chart_caption: str


def explain_mode(
    mode: str,
    *,
    threshold: float,
    record: IntervalRecord,
    reject_threshold: float | None = None,
) -> ModeExplanation:
    """Объяснить активный режим браковщика и подпись окраски графика."""
    canonical = _canonical_mode(mode)
    label = record.label if record is not None else "—"
    chart_caption = f"График и счётчики окрашены по режиму «{MODE_LABELS[canonical]}»."
    if canonical == "no_rejection":
        return ModeExplanation(
            mode=canonical,
            label=label,
            threshold_enabled=False,
            threshold=None,
            headline=("Без браковки: все валидные пары проходят, разрывы исключены."),
            grounds=(
                "Порог отключён: все валидные пары проходят.",
                "Разрывы исключены из решений и считаются отдельно.",
                "Фиктивный балл убран: score не показывается.",
            ),
            chart_caption=chart_caption,
        )
    if canonical == "legacy":
        v1 = explain_v1(record, threshold=float(threshold))
        return ModeExplanation(
            mode=canonical,
            label=label,
            threshold_enabled=True,
            threshold=float(threshold),
            headline=v1.headline,
            grounds=v1.grounds,
            chart_caption=chart_caption,
        )
    reject = 0.35 if reject_threshold is None else float(reject_threshold)
    v2 = explain_v2(
        record,
        accept_threshold=float(threshold),
        reject_threshold=reject,
    )
    if canonical == "v2_ecg":
        return ModeExplanation(
            mode=canonical,
            label=label,
            threshold_enabled=True,
            threshold=float(threshold),
            headline=v2.headline,
            grounds=v2.grounds,
            chart_caption=chart_caption,
        )
    ppg = explain_ppg(record, mode=canonical)
    return ModeExplanation(
        mode=canonical,
        label=label,
        threshold_enabled=True,
        threshold=float(threshold),
        headline=ppg.headline,
        grounds=tuple(dict.fromkeys(ppg.grounds + v2.grounds)),
        chart_caption=chart_caption,
    )


# ---------------------------------------------------------------------------
# Сборка разбора выбранной пары
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairExplanation:
    index_label: str
    duration_text: str
    start_abs: int
    end_abs: int
    label_text: str
    mode: ModeExplanation
    v1: V1Explanation | None
    v2: V2Explanation | None
    ppg: PpgExplanation | None
    headline: str
    grounds: tuple[str, ...]
    deciding_reason: str | None
    origin_text: str
    v1_missing_text: str | None
    v2_missing_text: str | None
    v1_threshold: float
    v2_threshold: float


def explain_pair(
    *,
    record: IntervalRecord,
    v1_record: IntervalRecord | None,
    v2_record: IntervalRecord | None,
    mode: str,
    threshold: float,
    legacy_threshold: float,
    v2_threshold: float,
    reject_threshold: float = 0.35,
    load_start: int = 0,
    index: int | None = None,
    count: int | None = None,
) -> PairExplanation:
    """Собрать разбор выбранной пары: v1, v2, PPG, режим и координаты."""
    canonical = _canonical_mode(mode)
    v1_threshold = (
        float(threshold) if canonical == "legacy" else float(legacy_threshold)
    )
    v2_threshold_used = (
        float(threshold) if canonical == "v2_ecg" else float(v2_threshold)
    )
    v1 = (
        explain_v1(v1_record, threshold=v1_threshold) if v1_record is not None else None
    )
    v2 = (
        explain_v2(
            v2_record,
            accept_threshold=v2_threshold_used,
            reject_threshold=float(reject_threshold),
        )
        if v2_record is not None
        else None
    )
    ppg = (
        explain_ppg(record, mode=canonical, ecg_record=v2_record)
        if canonical in ("v2_ppg", "v2_auto")
        else None
    )
    mode_exp = explain_mode(
        canonical,
        threshold=float(threshold),
        record=record,
        reject_threshold=float(reject_threshold),
    )
    if canonical in ("v2_ecg", "v2_ppg", "v2_auto"):
        active_v2 = explain_v2(
            record,
            accept_threshold=float(threshold),
            reject_threshold=float(reject_threshold),
        )
        deciding_reason = active_v2.deciding_reason
        origin_text = explain_decision_origin(
            record,
            accept_threshold=float(threshold),
            reject_threshold=float(reject_threshold),
        )
    elif canonical == "legacy":
        deciding_reason = v1.reasons[0] if v1 is not None and v1.reasons else None
        origin_text = V1_ORIGIN_TEXT
    else:
        deciding_reason = None
        origin_text = NO_REJECTION_ORIGIN_TEXT
    if index is not None and count is not None:
        index_label = f"RR {int(index) + 1} из {int(count)}"
    elif index is not None:
        index_label = f"RR №{int(index) + 1}"
    else:
        index_label = "RR"
    return PairExplanation(
        index_label=index_label,
        duration_text=format_ms(record.duration_s),
        start_abs=int(load_start + record.start),
        end_abs=int(load_start + record.end),
        label_text=decision_badge(record.label),
        mode=mode_exp,
        v1=v1,
        v2=v2,
        ppg=ppg,
        headline=mode_exp.headline,
        grounds=mode_exp.grounds,
        deciding_reason=deciding_reason,
        origin_text=origin_text,
        v1_missing_text="нет соответствующей пары" if v1_record is None else None,
        v2_missing_text="нет соответствующей пары" if v2_record is None else None,
        v1_threshold=v1_threshold,
        v2_threshold=v2_threshold_used,
    )


# ---------------------------------------------------------------------------
# Условие учебных примеров
# ---------------------------------------------------------------------------


def _condition_fallback(example_id: str) -> str:
    if example_id == "three_pulses":
        return "Мы убрали средний пик из списка. Сама ЭКГ не изменилась."
    return "Мы убрали один пик из списка. Сама ЭКГ не изменилась."


def explain_condition(example_id: str, signal_state: Any) -> str:
    """Неизменное условие примера: пик исключён нами из списка, не детектором."""
    fs = int(getattr(signal_state, "fs", 0) or 0)
    load_start = int(getattr(signal_state, "load_start", 0) or 0)
    visible_reference = getattr(signal_state, "visible_reference", None)
    visible_peaks = getattr(signal_state, "visible_peaks", None)
    if fs <= 0 or visible_reference is None or visible_peaks is None:
        return _condition_fallback(example_id)
    ref = sorted(int(p) for p in visible_reference)
    peaks = {int(p) for p in visible_peaks}
    excluded = [p for p in ref if p not in peaks]
    if not excluded:
        return _condition_fallback(example_id)
    chosen: tuple[int | None, int, int | None] | None = None
    for sample in excluded:
        idx = ref.index(sample)
        if 0 < idx < len(ref) - 1:
            chosen = (ref[idx - 1], sample, ref[idx + 1])
            break
    if chosen is None:
        chosen = (None, excluded[0], None)
    prev, sample, nxt = chosen
    abs_sample = load_start + sample
    time_s = abs_sample / fs
    lead = (
        "Мы убрали средний пик из списка"
        if example_id == "three_pulses"
        else "Мы убрали один пик из списка"
    )
    text = f"{lead}: {abs_sample} ({time_s:.2f} с). Сама ЭКГ не изменилась."
    if prev is not None and nxt is not None:
        left_ms = (sample - prev) / fs * 1000.0
        right_ms = (nxt - sample) / fs * 1000.0
        merged_s = (nxt - prev) / fs
        if abs(left_ms - right_ms) < 0.5:
            text += (
                f" Два интервала по {left_ms:.0f} мс превратились в один "
                f"длиной {format_ms(merged_s)}."
            )
        else:
            text += (
                f" Два интервала по {left_ms:.0f} и {right_ms:.0f} мс "
                f"превратились в один длиной {format_ms(merged_s)}."
            )
    return text


# ---------------------------------------------------------------------------
# Происхождение решения, эталон, x02, источник пиков, переходы, конфигурация
# ---------------------------------------------------------------------------


def explain_decision_origin(
    record: IntervalRecord,
    *,
    accept_threshold: float,
    reject_threshold: float,
) -> str:
    """Как получен итоговый балл v2 и что означают пороги."""
    parts = [ORIGIN_TEXT]
    score_note = _score_origin_note(record.score)
    if score_note:
        parts.append(score_note)
    if any(reason in HARD_REASONS for reason in record.reasons):
        parts.append(
            "Жёсткая причина не зависит от порога: смена порога может ничего "
            "не изменить."
        )
    parts.append(
        "Порядок проверок: сначала балл сравнивается с порогом отклонения "
        f"{format_threshold(reject_threshold)}, затем с порогом принятия "
        f"{format_threshold(accept_threshold)}."
    )
    return " ".join(parts)


def explain_no_reference() -> str:
    """Пояснение при отсутствии эталона."""
    return (
        "Эталон отсутствует: точность не показывается, доступны только "
        "счётчики и сравнение решений на одних и тех же пиках."
    )


@dataclass(frozen=True)
class X02Explanation:
    visible_text: str
    whole_record_text: str | None
    warning: str | None


def explain_x02(
    spec: Any,
    signal_state: Any,
    summary: Mapping[str, Any] | None,
) -> X02Explanation:
    """Видимый участок x02 отдельно от чисел всей записи по таблице."""
    fs = int(getattr(signal_state, "fs", 0) or 0)
    vis_start = int(getattr(signal_state, "vis_start", 0) or 0)
    vis_end = int(getattr(signal_state, "vis_end", 0) or 0)
    visible_duration = (vis_end - vis_start) / fs if fs > 0 else 0.0
    duration_s = float(getattr(spec, "duration_s", 0.0) or 0.0)
    n_samples = int(getattr(spec, "n_samples", 0) or 0)
    visible_text = (
        "**x02: видимый участок и вся запись.** Текущий видимый участок: "
        f"{vis_start / fs if fs > 0 else 0.0:.1f}–"
        f"{vis_end / fs if fs > 0 else 0.0:.1f} с "
        f"({vis_end - vis_start} отсчётов, {visible_duration:.1f} с). "
        f"Вся запись x02 длительностью {duration_s:.1f} с "
        f"({duration_s / 3600:.2f} ч) содержит {n_samples} отсчётов. "
        "Числа для всей записи ниже взяты из проверенных таблиц, а не "
        "пересчитаны по видимому фрагменту."
    )
    if summary is None:
        return X02Explanation(
            visible_text=visible_text,
            whole_record_text=None,
            warning=(
                "Таблица apnea_records.csv для x02 не найдена; числа для всей "
                "записи недоступны."
            ),
        )
    row = summary.get("record", {})
    whole_record_text = (
        f"**Вся запись x02 по таблице `{summary.get('table', '—')}`**: метод "
        f"{summary.get('method', '—')}, режим `{summary.get('mode', '—')}`, "
        f"порог {format_threshold(summary.get('threshold'))}, источник — "
        f"{summary.get('source', '—')}. "
        f"Предложено RR: {row.get('count_proposed')}; принято: "
        f"{row.get('count_issued')}; на проверке: {row.get('count_review')}; "
        f"отклонено: {row.get('count_reject')}; разрывы: "
        f"{row.get('count_breaks')}. Покрытие: {row.get('coverage')}, "
        f"MAE: {row.get('mae')} мс, ошибок > 50 мс: {row.get('count_bad')}. "
        "Большее число отклонений не означает лучшее качество."
    )
    return X02Explanation(
        visible_text=visible_text,
        whole_record_text=whole_record_text,
        warning=None,
    )


def explain_peak_source(
    peak_source: str,
    detector: str,
    method: str | None = None,
) -> str:
    """Откуда взяты пики: пример, сохранённый поток или новая детекция."""
    if peak_source == "passed":
        return "Пики заданы в примере (переданные пики): детектор не выбирал их."
    if peak_source == "saved_stream":
        name = method or detector or "неизвестный метод"
        return (
            f"Пики восстановлены из сохранённого потока метода {name}, "
            "без повторной детекции."
        )
    if peak_source == "detected":
        name = detector or "неизвестный детектор"
        return f"Пики найдены детектором {name} на выбранном участке."
    if peak_source == "none":
        return "Пики не определены."
    return f"Источник пиков: {peak_source}."


def explain_transition(kind: str) -> str:
    """Короткое сообщение о переходе между сохранённым и свободным расчётом."""
    if kind == "group":
        return (
            "Запись изменена: контрольный случай сброшен, выполнен свободный "
            "расчёт на выбранном участке."
        )
    reset = {
        "detector": "детектор",
        "segment": "сегмент",
        "bounds": "границы окна",
        "noise": "помеха",
        "record": "запись",
    }
    keep = {
        "threshold": "порог",
        "rejection": "браковщик",
        "mode": "браковщик",
    }
    if kind in reset:
        return (
            f"Изменение: {reset[kind]}. Контрольный случай сброшен, выполнен "
            "свободный расчёт на выбранном участке."
        )
    if kind in keep:
        return f"Изменение: {keep[kind]}. Поток пиков и выбранная пара сохранены."
    if kind in ("stream_unavailable", "saved_stream_unavailable"):
        return (
            "Сохранённый поток пиков недоступен: выполнен свободный расчёт на "
            "выбранном участке."
        )
    return f"Переход ({kind}): проверьте источник пиков и выбранную пару."


@dataclass(frozen=True)
class ConfigDiffExplanation:
    ok: bool
    source: str
    reason: str | None
    differences: tuple[str, ...]
    text: str
    reset_text: str


def _config_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    section = config.get("rejection_v2", {})
    if not isinstance(section, Mapping):
        section = {}
    threshold = section.get("accept_threshold", config.get("threshold", 0.65))
    return {
        "mode": str(config.get("rejection_mode", "v2_ecg")),
        "threshold": float(threshold),
        "detector": str(config.get("primary_detector", "neurokit")),
        "noise_kind": "none",
        "noise_variant": "control",
        "noise_channel": "ecg",
        "noise_level": 0.25,
        "seed": int(config.get("seed", 20261219)),
    }


def _settings_differences(
    expected: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> tuple[str, ...]:
    labels = {
        "mode": "Режим",
        "threshold": "Порог",
        "detector": "Детектор",
        "noise_kind": "Тип помехи",
        "noise_variant": "Вариант помехи",
        "noise_channel": "Канал помехи",
        "noise_level": "Интенсивность помехи",
        "seed": "Seed помехи",
    }
    differences: list[str] = []
    for key, title in labels.items():
        if key not in settings:
            continue
        if key == "threshold" and settings.get("mode") == "no_rejection":
            continue
        actual = settings[key]
        base = expected[key]
        if key == "threshold":
            if abs(float(actual) - float(base)) <= 1e-9:
                continue
            differences.append(
                f"{title}: {format_threshold(actual)} вместо {format_threshold(base)}."
            )
        elif key == "noise_level":
            if abs(float(actual) - float(base)) <= 1e-9:
                continue
            differences.append(f"{title}: {actual} вместо {base}.")
        elif key == "seed":
            if int(actual) == int(base):
                continue
            differences.append(f"{title}: {actual} вместо {base}.")
        else:
            if str(actual) == str(base):
                continue
            differences.append(f"{title}: {actual} вместо {base}.")
    return tuple(differences)


def explain_verified_config_diff(
    config: Mapping[str, Any],
    settings: Mapping[str, Any],
    status: Mapping[str, Any],
) -> ConfigDiffExplanation:
    """Отличия текущих настроек от проверенной конфигурации и источник резерва.

    ``settings`` — отображение с ключами ``mode``, ``threshold``, ``detector``,
    ``noise_kind``, ``noise_variant``, ``noise_channel``, ``noise_level``,
    ``seed``; отсутствующие ключи не сравниваются.
    """
    ok = bool(status.get("ok"))
    source = str(status.get("source") or "встроенные значения")
    reason = status.get("reason")
    expected = _config_defaults(config)
    differences = _settings_differences(expected, settings)
    parts: list[str] = []
    if ok:
        parts.append("Проверенная конфигурация (frozen_config.json) прошла проверку.")
    else:
        parts.append(
            f"Рабочая конфигурация не прошла проверку: {reason}. "
            f"Демонстрационные настройки взяты из {source}; это не "
            "зафиксированная рабочая конфигурация."
        )
    if differences:
        parts.append("Отличия от исходных настроек: " + " ".join(differences))
    else:
        parts.append("Отличий от исходных настроек нет.")
    if not ok:
        threshold = expected["threshold"]
        if source == "configs/next.json":
            parts.append(
                f"Значение {format_threshold(threshold)} из configs/next.json — "
                "демонстрационный порог, а не зафиксированный."
            )
        else:
            parts.append(
                f"Значение {format_threshold(threshold)} из источника "
                f"«{source}» — демонстрационный порог, а не зафиксированный."
            )
    reset_text = (
        "Сброс возвращает фактические исходные настройки из этого источника. "
        f"Источник: {source}."
    )
    return ConfigDiffExplanation(
        ok=ok,
        source=source,
        reason=str(reason) if reason else None,
        differences=differences,
        text=" ".join(parts),
        reset_text=reset_text,
    )


def reset_message(
    status: Mapping[str, Any],
    config: Mapping[str, Any],
) -> str:
    """Сообщение после сброса настроек к фактическому источнику."""
    defaults = _config_defaults(config)
    threshold = defaults["threshold"]
    detector = defaults["detector"]
    mode = defaults["mode"]
    if status.get("ok"):
        return (
            "Восстановлены зафиксированные параметры (frozen_config.json): "
            f"{mode}, порог {format_threshold(threshold)}, детектор {detector}, "
            "без помехи."
        )
    source = status.get("source") or "встроенные значения"
    return (
        "Восстановлены демонстрационные настройки "
        f"(источник: {source}; не зафиксированная рабочая конфигурация): "
        f"{mode}, порог {format_threshold(threshold)}, детектор {detector}, "
        "без помехи."
    )
