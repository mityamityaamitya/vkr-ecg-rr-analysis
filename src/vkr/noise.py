import hashlib
import math
from typing import Any

import numpy as np
from scipy import signal


def variants(x: np.ndarray, fs: int, key: str, c: dict):
    """Маска задана полуинтервалом [start,stop) для каждого затронутого канала."""
    yield x.copy(), dict(kind="control", level=0, target="none"), []
    for kind in ("contact", "motion", "breathing", "weak"):
        for target in ["ecg", "ppg", "both"] if x.shape[1] == 2 else ["ecg"]:
            for level in c["levels"]:
                y = x.copy()
                details = []
                for i, name in enumerate(("ecg", "ppg")[: x.shape[1]]):
                    if target not in (name, "both"):
                        continue
                    seed = int.from_bytes(
                        hashlib.sha256(
                            f"{c['seed']}/{key}/{kind}/{name}".encode()
                        ).digest()[:6]
                    )
                    rng = np.random.default_rng(seed)
                    n = len(x)
                    t = np.arange(n) / fs
                    a, b = 0, n
                    if kind in ("contact", "motion"):
                        a = n // 3
                        b = a + int(n * (level * 0.45 if kind == "contact" else 0.4))
                    z = x[a:b, i]
                    amp = 1.0
                    snr = np.nan
                    s = z - z.mean()
                    scale = x[:, i].std()
                    if kind == "contact":
                        y[a:b, i] = np.nan
                    else:
                        match kind:
                            case "weak":
                                amp = 1 - level
                                noise = rng.normal(0, 0.15 * scale, len(z))
                            case "motion":
                                wave = np.sin(
                                    2 * np.pi * (2.2 + i) * t[a:b] + rng.uniform(0, 6)
                                )
                                noise = (
                                    level
                                    * np.hanning(len(z))
                                    * wave
                                    * (scale * (5 + i) + 0.8 * s)
                                )
                            case "breathing":
                                noise = (
                                    level
                                    * (scale * (2 + i) + 0.25 * s)
                                    * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6))
                                )
                        y[a:b, i] = z.mean() + s * amp + noise
                        snr = 10 * np.log10(np.mean((amp * s) ** 2) / np.mean(noise**2))
                    details.append(
                        dict(
                            channel=name,
                            seed=seed,
                            start=a,
                            stop=b,
                            duration_s=(b - a) / fs,
                            fraction=(b - a) / n,
                            amplitude=amp,
                            snr_db=snr,
                        )
                    )
                yield y, dict(kind=kind, level=level, target=target), details


_DEFAULT_V2: dict[str, Any] = {
    "contact_variants": [
        "dropout",
        "flat",
        "near_constant",
        "saturation",
        "step",
        "partial",
    ],
    "motion_variants": [
        "center",
        "early",
        "late",
        "high_freq",
        "long_burst",
        "edge",
    ],
    "breathing_variants": ["base", "fast", "phase"],
    "weak_variants": ["attenuation", "snr"],
    "weak_snr_db": [12.0, 6.0, 0.0],
    "near_constant_noise": 0.01,
    "saturation_percentiles": [10.0, 90.0],
    "step_scale": 3.0,
    "partial_period_s": 0.8,
    "partial_drop_fraction": [0.1, 0.5],
    "motion_freqs": {
        "center": 2.2,
        "early": 2.2,
        "late": 2.2,
        "high_freq": 4.5,
        "long_burst": 2.2,
        "edge": 2.2,
    },
    "motion_starts": {
        "center": 1 / 3,
        "early": 0.05,
        "late": 0.55,
        "high_freq": 1 / 3,
        "long_burst": 1 / 3,
        "edge": 0.0,
    },
    "motion_durations": {
        "center": 0.4,
        "early": 0.4,
        "late": 0.4,
        "high_freq": 0.4,
        "long_burst": 0.6,
        "edge": 0.15,
    },
    "breathing_freqs": {"base": 0.3, "fast": 0.5, "phase": 0.3},
    "breathing_phase_shift": {"base": 0.0, "fast": 0.0, "phase": math.pi / 2},
}


def _v2_config(c: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in _DEFAULT_V2.items():
        if isinstance(value, dict):
            out[key] = dict(value)
        elif isinstance(value, list):
            out[key] = list(value)
        else:
            out[key] = value
    extra = c.get("noise_v2", {})
    if isinstance(extra, dict):
        for key, value in extra.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key].update(value)
            else:
                out[key] = value
    return out


def _seed(
    c: dict, key: str, kind: str, channel: str, level: float, variant: str
) -> int:
    text = f"{c.get('seed', 20261219)}/{key}/{kind}/{channel}/{level}/{variant}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def _mean(z: np.ndarray) -> float:
    finite = z[np.isfinite(z)]
    return float(np.mean(finite)) if len(finite) else 0.0


def _snr_db(useful: np.ndarray, noise: np.ndarray) -> float:
    if not len(useful):
        return float("nan")
    pu = float(np.mean(np.square(useful)))
    pn = float(np.mean(np.square(noise)))
    if not (np.isfinite(pu) and np.isfinite(pn)) or pu <= 0 or pn <= 0:
        return float("nan")
    return float(10 * np.log10(pu / pn))


def _peaks(x: np.ndarray, fs: int, ch: int) -> np.ndarray:
    z = x[:, ch]
    finite = np.isfinite(z)
    if int(finite.sum()) < 3:
        return np.array([], dtype=int)
    zf = z[finite]
    med = float(np.median(zf))
    scale = float(np.std(zf))
    if scale <= 0:
        return np.array([], dtype=int)
    y = np.abs(z - med) if ch == 0 else (z - med)
    y = np.where(np.isfinite(y), y, 0.0)
    peaks = signal.find_peaks(
        y, distance=max(1, int(0.3 * fs)), prominence=0.3 * scale
    )[0]
    return peaks.astype(int)


def _apply_v2(
    y: np.ndarray,
    x: np.ndarray,
    fs: int,
    t: np.ndarray,
    i: int,
    name: str,
    kind: str,
    variant: str,
    level: float,
    level_index: int,
    rng: np.random.Generator,
    p: dict[str, Any],
    peaks: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    n = len(x)
    z_all = x[:, i]
    finite = np.isfinite(z_all)
    scale = float(np.std(z_all[finite])) if finite.any() else 0.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    a, b = 0, n
    amp = 1.0
    snr = float("nan")
    params: dict[str, Any] = {}
    dropout_duration_s = 0.0
    dropout_fraction = 0.0

    if kind == "contact":
        a = n // 3
        b = min(n, a + int(n * level * 0.45))
        if b <= a:
            b = min(n, a + 1)
        z = x[a:b, i]
        s = z - _mean(z)
        zf = z[np.isfinite(z)]
        const = float(np.median(zf)) if len(zf) else 0.0
        if variant == "dropout":
            y[a:b, i] = np.nan
            amp = 0.0
            dropout_duration_s = (b - a) / fs
            dropout_fraction = (b - a) / n
            params = {"kind": "dropout"}
        elif variant == "flat":
            y[a:b, i] = const
            amp = 0.0
            snr = _snr_db(s, y[a:b, i] - z)
            params = {"constant": const}
        elif variant == "near_constant":
            noise_std = float(p["near_constant_noise"]) * scale
            noise = rng.normal(0.0, noise_std, len(z))
            y[a:b, i] = const + noise
            amp = float(p["near_constant_noise"])
            snr = _snr_db(s, y[a:b, i] - z)
            params = {"constant": const, "noise_std": noise_std}
        elif variant == "saturation":
            lo_p, hi_p = p["saturation_percentiles"]
            if len(zf):
                lo, hi = np.percentile(zf, [float(lo_p), float(hi_p)])
            else:
                lo, hi = const - scale, const + scale
            if hi <= lo:
                lo, hi = const - scale, const + scale
            y[a:b, i] = np.clip(z, lo, hi)
            amp = float((hi - lo) / scale)
            snr = _snr_db(s, y[a:b, i] - z)
            params = {"rail_low": float(lo), "rail_high": float(hi)}
        elif variant == "step":
            step_amp = float(p["step_scale"]) * level * scale
            y[a:b, i] = z + step_amp
            amp = step_amp
            snr = _snr_db(s, np.full(len(z), step_amp))
            params = {"step_amp": step_amp}
        elif variant == "partial":
            period = max(1, int(round(float(p["partial_period_s"]) * fs)))
            f0, f1 = p["partial_drop_fraction"]
            drop_frac = float(f0) + (float(f1) - float(f0)) * level
            drop_len = max(1, int(round(period * drop_frac)))
            att = 1.0 - 0.5 * level
            y[a:b, i] = _mean(z) + s * att
            drop_total = 0
            intervals: list[list[int]] = []
            pos = a
            while pos < b:
                end = min(b, pos + drop_len)
                y[pos:end, i] = const
                drop_total += end - pos
                intervals.append([int(pos), int(end)])
                pos += period
            amp = att
            snr = _snr_db(s, y[a:b, i] - z)
            dropout_duration_s = drop_total / fs
            dropout_fraction = drop_total / n
            params = {
                "period_s": period / fs,
                "drop_len_s": drop_len / fs,
                "drop_fraction": drop_frac,
                "attenuation": att,
                "dropout_intervals": intervals,
                "dropout_duration_s": dropout_duration_s,
                "dropout_fraction": dropout_fraction,
            }
        else:
            raise ValueError(f"unknown contact variant: {variant}")
    elif kind == "motion":
        start_frac = float(p["motion_starts"].get(variant, 1 / 3))
        dur_frac = float(p["motion_durations"].get(variant, 0.4))
        freq = float(p["motion_freqs"].get(variant, 2.2)) + i
        a = int(start_frac * n)
        b = min(n, a + int(dur_frac * n))
        if b <= a:
            b = min(n, a + 1)
        z = x[a:b, i]
        s = z - _mean(z)
        phase = float(rng.uniform(0, 2 * np.pi))
        wave = np.sin(2 * np.pi * freq * t[a:b] + phase)
        noise = level * np.hanning(len(z)) * wave * (scale * (5 + i) + 0.8 * s)
        y[a:b, i] = _mean(z) + s + noise
        amp = level
        snr = _snr_db(s, noise)
        params = {
            "start_frac": start_frac,
            "duration_frac": dur_frac,
            "freq_hz": freq,
            "phase_rad": phase,
        }
    elif kind == "breathing":
        freq = float(p["breathing_freqs"].get(variant, 0.3))
        shift = float(p["breathing_phase_shift"].get(variant, 0.0))
        z = x[:, i]
        s = z - _mean(z)
        phase = float(rng.uniform(0, 2 * np.pi)) + shift
        noise = (
            level * (scale * (2 + i) + 0.25 * s) * np.sin(2 * np.pi * freq * t + phase)
        )
        y[:, i] = _mean(z) + s + noise
        amp = level
        snr = _snr_db(s, noise)
        params = {"freq_hz": freq, "phase_rad": phase}
    elif kind == "weak":
        z = x[:, i]
        s = z - _mean(z)
        if variant == "attenuation":
            amp = 1.0 - level
            noise_std = 0.15 * scale
            noise = rng.normal(0.0, noise_std, len(z))
            y[:, i] = _mean(z) + s * amp + noise
            snr = _snr_db(amp * s, noise)
            params = {"amp": amp, "noise_std": noise_std}
        elif variant == "snr":
            targets = p["weak_snr_db"]
            target = float(targets[min(level_index, len(targets) - 1)])
            amp = 1.0 - level
            useful = amp * s
            pu = float(np.mean(np.square(useful))) if len(useful) else 0.0
            noise = rng.normal(0.0, 1.0, len(z))
            if pu > 0 and np.isfinite(pu):
                desired = pu / (10.0 ** (target / 10.0))
                pn = float(np.mean(np.square(noise)))
                if pn > 0:
                    noise = noise * np.sqrt(desired / pn)
            else:
                noise = np.zeros(len(z))
            y[:, i] = _mean(z) + useful + noise
            snr = _snr_db(useful, noise)
            params = {
                "target_snr_db": target,
                "amp": amp,
                "noise_std": float(np.std(noise)),
            }
        else:
            raise ValueError(f"unknown weak variant: {variant}")
    else:
        raise ValueError(kind)

    edge = bool(a == 0 or b == n)
    edge_margin_s = float(min(a, n - b) / fs)
    in_mask = (peaks >= a) & (peaks < b) if len(peaks) else np.zeros(0, dtype=bool)
    crosses_peak = bool(np.any(in_mask))
    peak_count = int(np.sum(in_mask))
    return dict(
        kind=kind,
        variant=variant,
        channel=name,
        seed=seed,
        start=int(a),
        stop=int(b),
        duration_s=float((b - a) / fs),
        fraction=float((b - a) / n),
        amplitude=float(amp),
        snr_db=float(snr),
        params=params,
        edge=edge,
        edge_margin_s=edge_margin_s,
        crosses_peak=crosses_peak,
        peak_count=peak_count,
        dropout_duration_s=float(dropout_duration_s),
        dropout_fraction=float(dropout_fraction),
    )


def variants_v2(
    x: np.ndarray,
    fs: int,
    key: str,
    c: dict,
    peaks: np.ndarray | None = None,
):
    """Расширенные сценарии помех v2.

    Детерминированный seed зависит от seed/ключа/вида/канала/уровня/варианта.
    При target=ppg ЭКГ не изменяется; при target=ecg не изменяется PPG.
    """
    p = _v2_config(c)
    levels = [float(v) for v in c.get("levels", [0.25, 0.55, 0.85])]
    n = len(x)
    t = np.arange(n) / fs
    channels = ("ecg", "ppg")[: x.shape[1]]
    targets = ["ecg", "ppg", "both"] if x.shape[1] == 2 else ["ecg"]
    peak_map: dict[str, np.ndarray] = {}
    for i, name in enumerate(channels):
        if peaks is not None and i == 0:
            peak_map[name] = np.asarray(peaks, dtype=int)
        else:
            peak_map[name] = _peaks(x, fs, i)
    yield (
        x.copy(),
        dict(kind="control", level=0, target="none", variant="control"),
        [],
    )
    for kind in ("contact", "motion", "breathing", "weak"):
        variants_list = list(p[f"{kind}_variants"])
        for target in targets:
            for level_index, level in enumerate(levels):
                for variant in variants_list:
                    y = x.copy()
                    details = []
                    for i, name in enumerate(channels):
                        if target not in (name, "both"):
                            continue
                        seed = _seed(c, key, kind, name, level, variant)
                        rng = np.random.default_rng(seed)
                        details.append(
                            _apply_v2(
                                y,
                                x,
                                fs,
                                t,
                                i,
                                name,
                                kind,
                                variant,
                                level,
                                level_index,
                                rng,
                                p,
                                peak_map[name],
                                seed,
                            )
                        )
                    yield (
                        y,
                        dict(
                            kind=kind,
                            level=level,
                            target=target,
                            variant=variant,
                        ),
                        details,
                    )
