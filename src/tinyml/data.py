"""Synthetic machine-vibration windows (motor / pump / transformer-style condition monitoring).

Classes: 0 healthy, 1 imbalance (strong 1x), 2 looseness (1x + harmonics), 3 bearing defect (periodic impulses
ringing at high frequency). 256 samples at 2 kHz. Features are computed on the host (the MCU would compute
them too; here only the *classifier* is studied).
"""
from __future__ import annotations
import numpy as np

FS, N = 2000, 256
CLASSES = ["healthy", "imbalance", "looseness", "bearing"]
NF = 12


def make_window(cls: int, rng: np.random.Generator, noise: float = 1.0) -> np.ndarray:
    t = np.arange(N) / FS
    f0 = rng.uniform(24, 36)                      # shaft speed 24-36 Hz (varies per window)
    ph = rng.uniform(0, 2 * np.pi, 3)
    amp1 = rng.uniform(0.6, 1.0)
    x = amp1 * np.sin(2 * np.pi * f0 * t + ph[0])
    if cls == 1:
        x += rng.uniform(0.8, 1.6) * np.sin(2 * np.pi * f0 * t + ph[0])
    elif cls == 2:
        for h in (2, 3, 4):
            x += rng.uniform(0.25, 0.7) * np.sin(2 * np.pi * h * f0 * t + ph[h % 3])
    elif cls == 3:
        period = int(FS / rng.uniform(60, 110))
        fr = rng.uniform(450, 700)
        for s in range(rng.integers(0, period), N, period):
            n = np.arange(N - s)
            x[s:] += rng.uniform(0.9, 1.8) * np.exp(-n / 10.0) * np.sin(2 * np.pi * fr * n / FS)
    return x + rng.normal(0, 0.25 * noise, N)


def features(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2))
    mu = x.mean()
    sd = x.std() + 1e-9
    kurt = np.mean(((x - mu) / sd) ** 4)
    crest = np.max(np.abs(x)) / (rms + 1e-9)
    spec = np.abs(np.fft.rfft(x * np.hanning(N))) ** 2
    edges = np.linspace(0, len(spec), 9).astype(int)           # 8 equal bands up to 1 kHz
    bands = np.array([spec[edges[i]:edges[i + 1]].sum() for i in range(8)])
    bands = np.log10(bands + 1e-3)
    return np.concatenate([[rms, kurt, crest, np.abs(np.diff(x)).mean()], bands])[:NF]


def dataset(n_per_class: int, seed: int, noise: float = 1.0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(4):
        for _ in range(n_per_class):
            X.append(features(make_window(c, rng, noise))); y.append(c)
    X, y = np.array(X), np.array(y)
    p = rng.permutation(len(y))
    return X[p], y[p]
