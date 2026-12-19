import hashlib

import numpy as np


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
