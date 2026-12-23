"""Общие вычисления этапа 2: режимы, пороги, потери и агрегаты.

Модуль не содержит копии алгоритма браковки: признаки и баллы считаются
существующими функциями ``interval_rejection`` и ``rejection``, а решения —
единой функцией ``decision.decide_for_mode``. Здесь только перебор режимов и
порогов на одних и тех же признаках, исторический пониженный порог v2_auto,
классификация снятых интервалов и запись таблиц.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .decision import (
    decide_for_mode,
    decide_historical_lowered,
)
from .evaluation import match, metric
from .evaluation_v2 import evaluate_rr, metrics_from_counts

MODES = ("no_rejection", "legacy", "v2_ecg", "v2_ppg", "v2_auto")
MODE_ALIASES = {"v2": "v2_auto"}
DEFAULT_BASE_THRESHOLD = 0.75
DEFAULT_REJECT_THRESHOLD = 0.35
LOSS_CLASSES = ("correct", "wrong", "unknown")


def canonical_mode(mode: str) -> str:
    canonical = MODE_ALIASES.get(mode, mode)
    if canonical not in MODES:
        raise ValueError(f"Неизвестный режим: {mode}")
    return canonical


def historical_lowered_label(
    base_label: str,
    reasons: Iterable[str],
    score: float | None,
    threshold: float,
) -> str:
    """Обёртка над ``decision.decide_historical_lowered`` для этапа 2."""
    return decide_historical_lowered(base_label, reasons, score, threshold)


def labels_for_mode_threshold(
    mode: str,
    reasons: Sequence[Sequence[str]],
    scores: Sequence[float | None],
    params: Mapping[str, Any],
    threshold: float,
    *,
    base_labels: Sequence[str] | np.ndarray | None = None,
    ppg_requested: bool = False,
    ppg_available: bool = False,
    ppg_influenced: bool = False,
) -> np.ndarray:
    """Решения для одного режима и порога из уже посчитанных признаков."""
    canonical = canonical_mode(mode)
    n = len(reasons)
    if len(scores) != n or (base_labels is not None and len(base_labels) != n):
        raise ValueError("Разное число оценок, причин или решений")
    if canonical == "no_rejection":
        return np.full(n, "accept", dtype=object)
    if canonical == "legacy":
        t = float(threshold)
        # Единое поведение с decide_for_mode: отсутствие балла — review
        # (insufficient_context), а не reject и не максимальная уверенность.
        return np.array(
            [
                decide_for_mode(
                    (),
                    score,
                    params,
                    mode="legacy",
                    threshold=t,
                ).label
                for score in scores
            ],
            dtype=object,
        )
    if canonical == "v2_auto" and float(threshold) < float(
        params.get("accept_threshold", DEFAULT_BASE_THRESHOLD)
    ):
        if base_labels is None:
            base_labels = [
                decide_for_mode(
                    reasons[k],
                    scores[k],
                    params,
                    mode="v2_auto",
                    threshold=float(
                        params.get("accept_threshold", DEFAULT_BASE_THRESHOLD)
                    ),
                    ppg_requested=ppg_requested,
                    ppg_available=ppg_available,
                    ppg_influenced=ppg_influenced,
                ).label
                for k in range(n)
            ]
        # В признаках нет причины, зависящей от порога. Восстанавливаем её
        # только внутри диапазона review исходного правила.
        upper = float(params.get("accept_threshold", DEFAULT_BASE_THRESHOLD))
        lower = float(params.get("reject_threshold", DEFAULT_REJECT_THRESHOLD))
        labels = []
        for label, rs, score in zip(base_labels, reasons, scores, strict=True):
            if (
                label == "review"
                and not rs
                and score is not None
                and lower <= score < upper
            ):
                rs = ("borderline_score",)
            labels.append(historical_lowered_label(str(label), rs, score, threshold))
        return np.array(labels, dtype=object)
    return np.array(
        [
            decide_for_mode(
                reasons[k],
                scores[k],
                params,
                mode=canonical,
                threshold=float(threshold),
                ppg_requested=ppg_requested,
                ppg_available=ppg_available,
                ppg_influenced=ppg_influenced,
            ).label
            for k in range(n)
        ],
        dtype=object,
    )


def masks_from_labels(labels: Sequence[str] | np.ndarray) -> dict[str, np.ndarray]:
    arr = np.asarray(labels, dtype=object)
    return {
        "keep": arr == "accept",
        "review": arr == "review",
        "reject": arr == "reject",
    }


def classify_interval(ok: bool, error_ms: float | None) -> str:
    """Класс интервала относительно эталона: correct / wrong / unknown.

    ``unknown`` — нет соседней эталонной пары (интервал нельзя сопоставить).
    Для полного эталона несопоставленный принятый интервал в метрике ``wrong``
    считается ошибкой, но в таблице потерь показывается отдельно как
    неизвестный, чтобы не смешивать доказанную ошибку и отсутствие пары.
    """
    if not ok:
        return "unknown"
    if error_ms is None or not np.isfinite(error_ms):
        return "unknown"
    return "correct" if abs(float(error_ms)) <= 50.0 else "wrong"


def interval_truth(
    ref: np.ndarray,
    pred: np.ndarray,
    fs: int,
    ix: np.ndarray,
    rr: np.ndarray,
    tolerance_ms: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Соседство с эталоном и ошибка RR в мс для предложенных интервалов."""
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    ix = np.asarray(ix, dtype=int)
    rr = np.asarray(rr, dtype=float)
    idx = match(ref, pred, tolerance_ms * fs / 1000)
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(len(ix), np.nan)
    if len(ix):
        error[ok] = np.abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    return ok, error


def loss_counts(
    ok: np.ndarray,
    error: np.ndarray,
    keep_before: np.ndarray,
    keep_after: np.ndarray,
) -> dict[str, int]:
    """Сколько снятых интервалов были верными, ошибочными или неизвестными."""
    ok_arr = np.asarray(ok, dtype=bool)
    err = np.asarray(error, dtype=float)
    removed = np.asarray(keep_before, dtype=bool) & ~np.asarray(keep_after, dtype=bool)
    finite = np.isfinite(err)
    correct = removed & ok_arr & finite & (np.abs(err) <= 50.0)
    wrong = removed & ok_arr & finite & (np.abs(err) > 50.0)
    unknown = removed & ~(correct | wrong)
    return {
        "removed": int(removed.sum()),
        "correct": int(correct.sum()),
        "wrong": int(wrong.sum()),
        "unknown": int(unknown.sum()),
    }


def evaluate_many_stages(
    ref: np.ndarray,
    pred: np.ndarray,
    fs: int,
    ix: np.ndarray,
    rr: np.ndarray,
    stages: Mapping[str, Mapping[str, np.ndarray]],
    *,
    complete: bool = False,
    tolerance_ms: float = 100.0,
    breaks: int = 0,
    baseline_keeps: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Один расчёт сопоставления и счётчиков для многих режимов/порогов."""
    ref = np.asarray(ref, dtype=int)
    pred = np.asarray(pred, dtype=int)
    ix = np.asarray(ix, dtype=int)
    rr = np.asarray(rr, dtype=float)
    idx = match(ref, pred, tolerance_ms * fs / 1000)
    ok = (idx[ix] >= 0) & (idx[ix + 1] == idx[ix] + 1)
    error = np.full(len(ix), np.nan)
    if len(ix):
        error[ok] = np.abs(rr[ok] - np.diff(ref)[idx[ix[ok]]] * 1000 / fs)
    reference = max(0, len(ref) - 1)
    proposed = int(len(ix))
    tp = int((idx >= 0).sum())
    fp = int(len(pred) - tp)
    fn = int(len(ref) - tp)
    baseline_keeps = baseline_keeps or {}
    out_stages: dict[str, Any] = {}
    for name, masks in stages.items():
        keep = np.asarray(masks.get("keep", np.zeros(len(ix), dtype=bool)), dtype=bool)
        review = np.asarray(
            masks.get("review", np.zeros(len(ix), dtype=bool)), dtype=bool
        )
        reject = np.asarray(
            masks.get("reject", np.zeros(len(ix), dtype=bool)), dtype=bool
        )
        valid = keep & ok
        issued = int(keep.sum())
        matched = int(valid.sum())
        bad = int((error[valid] > 50).sum())
        absolute_ms = float(error[valid].sum())
        counts = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "proposed": proposed,
            "issued": issued,
            "matched": matched,
            "reference": reference,
            "absolute_ms": absolute_ms,
            "bad": bad,
            "unmatched_accepted": int(issued - matched),
            "review": int(review.sum()),
            "reject": int(reject.sum()),
            "breaks": int(breaks),
            "complete": bool(complete),
        }
        losses: dict[str, dict[str, int]] = {}
        for base_name, base_keep in baseline_keeps.items():
            losses[base_name] = loss_counts(
                ok, error, np.asarray(base_keep, dtype=bool), keep
            )
        accepted_classes = {
            "correct": int(
                (keep & ok & np.isfinite(error) & (np.abs(error) <= 50)).sum()
            ),
            "wrong": int((keep & ok & np.isfinite(error) & (np.abs(error) > 50)).sum()),
            "unknown": int((keep & ~ok).sum()),
        }
        out_stages[name] = {
            "counts": counts,
            "metrics": metrics_from_counts(counts),
            "losses": losses,
            "accepted_classes": accepted_classes,
        }
    return {
        "peaks": {
            "counts": {"tp": tp, "fp": fp, "fn": fn},
            "metrics": {
                "se": metric(tp, tp + fn),
                "ppv": metric(tp, tp + fp),
                "f1": metric(2 * tp, 2 * tp + fp + fn),
            },
        },
        "stages": out_stages,
    }


def evaluate_stages_with_losses(
    ref: np.ndarray,
    pred: np.ndarray,
    fs: int,
    ix: np.ndarray,
    rr: np.ndarray,
    stages: Mapping[str, Mapping[str, np.ndarray]],
    *,
    complete: bool = False,
    tolerance_ms: float = 100.0,
    breaks: int = 0,
    baseline_keeps: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Метрики ``evaluate_rr`` плюс потери относительно базовых режимов."""
    result = evaluate_rr(
        ref,
        pred,
        fs,
        ix,
        rr,
        stages,
        complete=complete,
        tolerance_ms=tolerance_ms,
        breaks=breaks,
    )
    ok, error = interval_truth(ref, pred, fs, ix, rr, tolerance_ms)
    baseline_keeps = baseline_keeps or {}
    for name, masks in stages.items():
        keep = np.asarray(masks.get("keep", np.zeros(len(ix), dtype=bool)), dtype=bool)
        losses: dict[str, dict[str, int]] = {}
        for base_name, base_keep in baseline_keeps.items():
            losses[base_name] = loss_counts(
                ok, error, np.asarray(base_keep, dtype=bool), keep
            )
        result["stages"][name]["losses"] = losses
    return result


def aggregate_counts_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    complete: bool = False,
) -> dict[str, Any]:
    """Суммы счётчиков из строк с полями ``count_*``."""
    keys = (
        "tp",
        "fp",
        "fn",
        "proposed",
        "issued",
        "matched",
        "reference",
        "absolute_ms",
        "bad",
        "unmatched_accepted",
        "review",
        "reject",
        "breaks",
    )
    total: dict[str, Any] = {key: 0 for key in keys}
    total["absolute_ms"] = 0.0
    for row in rows:
        for key in keys:
            value = row.get(f"count_{key}", row.get(key, 0))
            total[key] += float(value) if key == "absolute_ms" else int(value)
    total["complete"] = bool(complete)
    return total


def flatten_counts_metrics(
    counts: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, Any]:
    """Плоские счётчики и метрики с числителями/знаменателями."""
    from .evaluation_v2 import flatten_counts, flatten_metrics

    metrics = metrics_from_counts(counts)
    out: dict[str, Any] = {}
    out.update({f"{prefix}{k}": v for k, v in flatten_counts(counts).items()})
    out.update({f"{prefix}{k}": v for k, v in flatten_metrics(metrics).items()})
    return out


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_hash(paths: Iterable[Path], *, root: Path | None = None) -> str:
    """SHA-256 по отсортированному списку файлов: путь, размер, содержимое."""
    digest = hashlib.sha256()
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file())
    for path in sorted(files, key=lambda p: str(p)):
        rel = str(path.relative_to(root)) if root is not None else str(path)
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def make_regular_ecg(
    fs: int,
    seconds: int,
    bpm: float,
    *,
    seed: int = 20261219,
    amplitude: float = 1.0,
    polarity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ровный ритм с заданной частотой для проверки разных ритмов."""
    rng = np.random.default_rng(seed + fs + int(bpm))
    n = fs * seconds
    t = np.arange(n, dtype=float) / fs
    rr = 60.0 / float(bpm)
    peaks: list[int] = [int(round(0.5 * fs))]
    while True:
        nxt = peaks[-1] + int(round(rr * fs))
        if nxt >= n - int(0.35 * fs):
            break
        peaks.append(nxt)
    truth = np.asarray(peaks, dtype=int)
    y = 0.02 * np.sin(2 * np.pi * 0.25 * t)
    for k, p in enumerate(truth):
        amp = amplitude * (1.0 + 0.05 * np.sin(2 * np.pi * 0.1 * k))
        y += polarity * amp * np.exp(-0.5 * ((t - p / fs) / 0.022) ** 2)
        y += polarity * 0.18 * amp * np.exp(-0.5 * ((t - p / fs - 0.24) / 0.05) ** 2)
    y += rng.normal(0.0, 0.003, n)
    return y[:, None], truth
