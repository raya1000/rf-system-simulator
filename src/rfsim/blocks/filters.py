"""Analog filter prototypes applied to each carrier's envelope.

For every carrier the filter's response H(fc + f) over the envelope band is
turned into a causal FIR (frequency sampling, long enough for the slowest pole to decay
by 120 dB), and applied by overlap-save with state kept between
frames. Start-up transients and group delay are therefore real, which matters
for the narrow (Hz-wide) filters this simulator targets.

With noise on, a filter adds the thermal noise of its own loss: a matched
passive two-port at T0 delivers kT0 (1 - |H|^2) per Hz on top of the filtered
input noise, so the output noise floor stays at kT0 in the stopband.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from ..signal import thermal_noise
from ..units import KT0
from .base import IN, OUT, Block, register

DECAY_DB = 120.0  # FIR covers the impulse response down to this level
FIR_MAX = 1 << 20  # longest FIR, samples
FAST_LENGTH = 4  # filters that settle within this many samples are applied per frame in frequency


class AnalogFilter(Block):
    ports = {"in": IN, "out": OUT}
    defaults = {"order": 3, "type": "Butterworth", "ripple": 0.5, "stopband": 60.0}
    btype = "lowpass"
    passive = True

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._zpk = None
        self._taps: dict[float, np.ndarray] = {}
        self._hist: dict[float, np.ndarray] = {}
        self._noise_shape: dict[tuple[float, int], np.ndarray] = {}

    def edges_hz(self):
        return self.num("f0")

    def zpk(self):
        if self._zpk is not None:
            return self._zpk
        order = int(self.num("order"))
        wn = np.atleast_1d(self.edges_hz()) * 2 * math.pi
        wn = wn if wn.size > 1 else wn[0]
        kind = self.text("type").lower()
        if kind.startswith("cheb"):
            zpk = sps.cheby1(order, self.num("ripple"), wn, self.btype, analog=True, output="zpk")
        elif kind.startswith("bess"):
            zpk = sps.bessel(order, wn, self.btype, analog=True, output="zpk", norm="mag")
        elif kind.startswith("ellip"):
            zpk = sps.ellip(order, self.num("ripple"), self.num("stopband"), wn, self.btype,
                            analog=True, output="zpk")
        else:
            if not kind.startswith("butter"):
                self.warn(f"unknown filter type {kind!r}, using Butterworth")
            zpk = sps.butter(order, wn, self.btype, analog=True, output="zpk")
        self._zpk = zpk
        return zpk

    def response(self, f_hz):
        z, p, k = self.zpk()
        f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
        _, h = sps.freqs_zpk(z, p, k, worN=2 * math.pi * f_hz)
        return h

    def gain_db(self, f_hz: float) -> float:
        return float(20 * np.log10(np.abs(self.response(f_hz))[0] + 1e-300))

    def nf_db(self, f):
        return max(0.0, -self.gain_db(f))

    # -- envelope FIR --------------------------------------------------------
    def impulse_length(self) -> int:
        """Samples for the impulse response to decay by DECAY_DB, from the slowest pole."""
        _, p, _ = self.zpk()
        sigma = float(np.min(np.abs(np.real(p)))) if len(p) else math.inf
        if not math.isfinite(sigma) or sigma == 0:
            return FIR_MAX
        return int(min(FIR_MAX, math.ceil(self.settings.fs * DECAY_DB / (20 * math.log10(math.e)) / sigma)))

    def taps(self, fc: float) -> np.ndarray:
        if fc in self._taps:
            return self._taps[fc]
        length = self.impulse_length()
        n = 1 << int(math.ceil(math.log2(4 * length)))
        h = np.fft.ifft(self.response(fc + np.fft.fftfreq(n, 1 / self.settings.fs)))[:length]
        if fc == 0.0:
            h = h.real.astype(complex)
        self._taps[fc] = h
        return h

    def _filter(self, fc: float, x: np.ndarray) -> np.ndarray:
        if self.impulse_length() <= FAST_LENGTH:
            # response settles within a few samples: apply H directly per frame
            hf = self.response(fc + np.fft.fftfreq(len(x), 1 / self.settings.fs))
            return np.fft.ifft(np.fft.fft(x) * hf)
        h = self.taps(fc)
        hist = self._hist.get(fc)
        if hist is None:
            hist = np.zeros(len(h) - 1, dtype=complex)
        buf = np.concatenate([hist, x])
        y = sps.fftconvolve(buf, h)[len(h) - 1: len(h) - 1 + len(x)]
        self._hist[fc] = buf[-(len(h) - 1):]
        return y

    def _loss_noise(self, fc: float, n: int, rng) -> np.ndarray:
        key = (fc, n)
        shape = self._noise_shape.get(key)
        if shape is None:
            fs = self.settings.fs
            mag2 = np.abs(self.response(fc + np.fft.fftfreq(n, 1 / fs))) ** 2
            shape = np.sqrt(np.clip(1.0 - mag2, 0.0, None))
            self._noise_shape[key] = shape
        w = thermal_noise(n, KT0 * self.settings.fs, self.settings.z0, rng)
        return np.fft.ifft(np.fft.fft(w) * shape)

    def process(self, inputs):
        sig = inputs["in"]
        rng = self.settings.noise_rng()
        out = sig.empty_like()
        for fc, x in sig.comps.items():
            y = self._filter(fc, x)
            if rng is not None:
                y = y + self._loss_noise(fc, sig.n, rng)
            out.add(fc, y)
        return {"out": out}


def _band_edges(f0: float, bw: float) -> tuple[float, float]:
    """Edges with geometric centre f0 and arithmetic width bw."""
    lo = -bw / 2 + math.sqrt(bw**2 / 4 + f0**2)
    return lo, lo + bw


@register("lpf")
class LowPass(AnalogFilter):
    btype = "lowpass"


@register("hpf")
class HighPass(AnalogFilter):
    btype = "highpass"


@register("bpf")
class BandPass(AnalogFilter):
    btype = "bandpass"

    def edges_hz(self):
        return _band_edges(self.num("f0"), self.num("bw"))


@register("bsf")
class BandStop(AnalogFilter):
    btype = "bandstop"

    def edges_hz(self):
        return _band_edges(self.num("f0"), self.num("bw"))
