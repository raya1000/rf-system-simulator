"""Small stateful DSP helpers that keep their memory between frames."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps


class StatefulFIR:
    """FIR filter applied by overlap-save, with history carried across calls."""

    def __init__(self, taps: np.ndarray):
        self.h = np.asarray(taps)
        self.hist = np.zeros(len(self.h) - 1, dtype=complex)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.h) == 1:
            return self.h[0] * x
        buf = np.concatenate([self.hist, x])
        y = sps.fftconvolve(buf, self.h)[len(self.h) - 1: len(self.h) - 1 + len(x)]
        self.hist = buf[-(len(self.h) - 1):]
        return y


class Delay:
    """Integer-sample delay line with state."""

    def __init__(self, samples: int):
        self.buf = np.zeros(samples, dtype=complex)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.buf) == 0:
            return x
        both = np.concatenate([self.buf, x])
        self.buf = both[len(x):]
        return both[: len(x)]


def hilbert_taps(fs: float, f_low: float = 100.0, max_taps: int = 16385) -> np.ndarray:
    """Windowed ideal Hilbert transformer, accurate from about ``f_low`` to fs/2 - f_low."""
    n_taps = int(min(max_taps, 2 * math.ceil(4 * fs / f_low / 2) + 1))
    n = np.arange(n_taps) - (n_taps - 1) // 2
    h = np.zeros(n_taps)
    odd = n % 2 != 0
    h[odd] = 2.0 / (np.pi * n[odd])
    return h * np.blackman(n_taps)


class Analytic:
    """Real signal -> analytic signal (x + j H{x}), delayed by (N - 1) / 2 samples."""

    def __init__(self, fs: float, f_low: float = 100.0):
        h = hilbert_taps(fs, f_low)
        self.delay_samples = (len(h) - 1) // 2
        self.hilbert = StatefulFIR(h)
        self.delay = Delay(self.delay_samples)

    def __call__(self, x_real: np.ndarray) -> np.ndarray:
        x = np.asarray(x_real, dtype=float).astype(complex)
        return self.delay(x) + 1j * self.hilbert(x).real
