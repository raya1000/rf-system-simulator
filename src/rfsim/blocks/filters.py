"""Analog filter prototypes applied to each carrier's envelope.

The filter's response is evaluated at the absolute frequency of every FFT bin
(fc + f) and applied in the frequency domain. Records are treated as periodic,
which is exact for steady-state CW and adequate for this prototype.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal as sps

from .base import IN, OUT, Block, register


class AnalogFilter(Block):
    ports = {"in": IN, "out": OUT}
    defaults = {"order": 3, "type": "Butterworth", "ripple": 0.5}
    btype = "lowpass"

    def edges_hz(self):
        return self.num("f0")

    def zpk(self):
        order = int(self.num("order"))
        wn = np.atleast_1d(self.edges_hz()) * 2 * math.pi
        wn = wn if wn.size > 1 else wn[0]
        kind = self.text("type").lower()
        if kind.startswith("cheb"):
            return sps.cheby1(order, self.num("ripple"), wn, self.btype, analog=True, output="zpk")
        if kind.startswith("bess"):
            return sps.bessel(order, wn, self.btype, analog=True, output="zpk", norm="mag")
        if kind.startswith("ellip"):
            return sps.ellip(order, self.num("ripple"), self.num("stopband", 60.0), wn, self.btype, analog=True, output="zpk")
        if not kind.startswith("butter"):
            self.warn(f"unknown filter type {kind!r}, using Butterworth")
        return sps.butter(order, wn, self.btype, analog=True, output="zpk")

    def response(self, f_hz):
        z, p, k = self.zpk()
        f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
        _, h = sps.freqs_zpk(z, p, k, worN=2 * math.pi * f_hz)
        return h

    def gain_db(self, f_hz: float) -> float:
        return float(20 * np.log10(np.abs(self.response(f_hz))[0] + 1e-300))

    def nf_db(self, f):
        return max(0.0, -self.gain_db(f))

    def process(self, inputs):
        sig = inputs["in"]
        out = sig.empty_like()
        bins = np.fft.fftfreq(sig.n, 1 / sig.fs)
        for fc, x in sig.comps.items():
            h = self.response(fc + bins)
            out.add(fc, np.fft.ifft(np.fft.fft(x) * h))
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
