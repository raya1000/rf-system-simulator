"""Blocks described by measured S-parameters (Touchstone files).

Every connection is matched (as everywhere in the simulator), so the wave
leaving port j is the sum of S_ji times the wave entering each input port i;
reflections (S_ii) are read but have no effect. Between file frequencies the
response is interpolated after taking out the bulk delay, so coarse data with
many turns of phase (a cable) stay accurate.

A response with structure inside the envelope bandwidth becomes a causal FIR
like the analog filters; otherwise it is applied to each frame directly.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import signal as sps
from scipy.interpolate import PchipInterpolator

from ..signal import thermal_noise
from ..touchstone import read_touchstone
from ..units import KT0
from .base import IN, OUT, REF, Block, register
from .filters import FAST_LENGTH, FIR_MAX

EDGE_FLOOR = 1e-3  # band-edge response below this share of the peak needs no delay rounding


class SParameters(Block):
    """N-port from a Touchstone ``file``. Ports driven by another block are inputs and
    the rest are outputs; ``inputs`` ("1" or "1,3") sets them by hand. ``nf`` (dB)
    gives an active device's noise figure when the file has no noise data."""

    n_ports = 2

    def __init__(self, element, settings):
        super().__init__(element, settings)
        path = Path(self.text("file"))
        if not self.has("file"):
            raise ValueError(f"{self.refdes}: set file to a Touchstone file (.s{self.n_ports}p)")
        if not path.is_absolute():
            path = Path(settings.base_dir or ".") / path
        if not path.exists():
            raise FileNotFoundError(f"{self.refdes}: S-parameter file {path} not found")
        self.path = path
        self.data = read_touchstone(path)
        if self.data.ports != self.n_ports:
            raise ValueError(f"{self.refdes}: {path.name} has {self.data.ports} ports, the symbol has {self.n_ports}")
        self._s = self.data.renormalized(settings.z0)
        self.ports = dict(type(self).ports)
        self._interp: dict[tuple[int, int], tuple] = {}
        self._taps: dict[tuple[int, int, float], np.ndarray] = {}
        self._hist: dict[tuple[int, int, float], np.ndarray] = {}
        self._shape: dict[tuple[int, float, int], np.ndarray] = {}

    # -- ports -------------------------------------------------------------
    def set_inputs(self, inputs: set[int]) -> None:
        for k in range(1, self.n_ports + 1):
            self.ports[str(k)] = IN if k in inputs else OUT

    @property
    def in_ports(self) -> list[int]:
        return [k for k in range(1, self.n_ports + 1) if self.ports[str(k)] == IN]

    @property
    def out_ports(self) -> list[int]:
        return [k for k in range(1, self.n_ports + 1) if self.ports[str(k)] == OUT]

    # -- response ----------------------------------------------------------
    def s(self, out: int, inp: int, f_hz) -> np.ndarray:
        """S(out, inp) at any frequency; negative frequencies give the conjugate."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        fa = np.abs(f)
        grid = self.data.f
        key = (out, inp)
        if key not in self._interp:
            y = self._s[:, out - 1, inp - 1]
            tau = _bulk_delay(grid, y)
            flat = y * np.exp(2j * np.pi * grid * tau)
            itp = None if len(grid) < 2 else (PchipInterpolator(grid, flat.real), PchipInterpolator(grid, flat.imag))
            self._interp[key] = (tau, flat, itp)
        tau, flat, itp = self._interp[key]
        fc = np.clip(fa, grid[0], grid[-1])  # outside the data: hold the end value, keep the delay
        h = np.full(fa.shape, flat[0]) if itp is None else itp[0](fc) + 1j * itp[1](fc)
        h = h * np.exp(-2j * np.pi * fa * tau)
        return np.where(f < 0, np.conj(h), h)

    def response(self, f_hz):
        """Through response from the first input to the first output."""
        return self.s(self.out_ports[0], self.in_ports[0], f_hz)

    def _length(self, fc: float) -> int:
        """Samples needed for the envelope response around ``fc``: a few periods of the
        file's frequency step there (finer steps mean longer ringing), plus the delay."""
        fs, grid = self.settings.fs, self.data.f
        lo, hi = max(abs(fc) - fs / 2, 0.0), abs(fc) + fs / 2
        a = max(int(np.searchsorted(grid, lo, "right")) - 1, 0)
        b = min(int(np.searchsorted(grid, hi, "left")), len(grid) - 1)
        if hi <= grid[0] or lo >= grid[-1] or b <= a:
            return 1
        step = float(np.min(np.diff(grid[a:b + 1])))
        return int(min(FIR_MAX, math.ceil(4 * fs / step)))

    def _filter(self, out: int, inp: int, fc: float, x: np.ndarray) -> np.ndarray:
        fs = self.settings.fs
        self.s(out, inp, fc)
        delay = max(0.0, self._interp[(out, inp)][0]) * fs
        length = self._length(fc) + int(math.ceil(delay))
        if length <= FAST_LENGTH + 1:
            return np.fft.ifft(np.fft.fft(x) * self.s(out, inp, fc + np.fft.fftfreq(len(x), 1 / fs)))
        key = (out, inp, fc)
        h = self._taps.get(key)
        if h is None:
            n = 1 << int(math.ceil(math.log2(4 * length)))
            f = np.fft.fftfreq(n, 1 / fs)
            hf = self.s(out, inp, fc + f)
            hf = hf * np.exp(2j * np.pi * f * self._fraction(hf, n))
            h = np.fft.ifft(hf)[:length]
            if fc == 0.0:
                h = h.real.astype(complex)
            self._taps[key] = h
        hist = self._hist.get(key)
        if hist is None:
            hist = np.zeros(len(h) - 1, dtype=complex)
        buf = np.concatenate([hist, x])
        y = sps.fftconvolve(buf, h)[len(h) - 1: len(h) - 1 + len(x)]
        self._hist[key] = buf[-(len(h) - 1):]
        return y

    def _fraction(self, hf: np.ndarray, n: int) -> float:
        """Part-sample delay (s) to take out so that the envelope response joins up at the
        band edges. Without this a flat response with a part-sample delay would ring and
        lose its non-causal half. The carrier phase is not touched."""
        hi, lo = hf[n // 2 - 1], hf[n // 2 + 1]
        if min(abs(hi), abs(lo)) < EDGE_FLOOR * np.max(np.abs(hf)):
            return 0.0
        return float(-np.angle(hi * np.conj(lo)) / (2 * np.pi * self.settings.fs * (1 - 2 / n)))

    # -- noise ---------------------------------------------------------------
    @property
    def passive(self) -> bool:
        """No gain anywhere between the ports in use, and no noise figure given."""
        if self.has("nf"):
            return False
        sel = self._s[:, [o - 1 for o in self.out_ports]][:, :, [i - 1 for i in self.in_ports]]
        return sel.size == 0 or float(np.max(np.sum(np.abs(sel) ** 2, axis=2))) <= 1.0 + 1e-3

    def _nf_db(self, f) -> np.ndarray:
        f = np.abs(np.atleast_1d(np.asarray(f, dtype=float)))
        if self.has("nf"):
            return np.full(f.shape, self.num("nf"))
        if self.data.noise is not None and self.in_ports == [1]:
            return self.data.noise.nf_db(f)
        self.warn(f"{self.path.name} has gain but no noise data; treated as noiseless (set nf)")
        return np.zeros(f.shape)

    def nf_db(self, f):
        if self.passive:
            return max(0.0, float(-20 * np.log10(np.abs(self.response(f))[0] + 1e-300)))
        return float(self._nf_db(f)[0])

    def _noise(self, out: int, fc: float, n: int, rng) -> np.ndarray:
        key = (out, fc, n)
        shape = self._shape.get(key)
        if shape is None:
            f = fc + np.fft.fftfreq(n, 1 / self.settings.fs)
            g2 = [np.abs(self.s(out, i, f)) ** 2 for i in self.in_ports]
            if self.passive:  # total stays at kT0 whatever the loss
                p = 1.0 - sum(g2)
            else:
                p = (10 ** (self._nf_db(f) / 10) - 1.0) * g2[0]
            shape = self._shape[key] = np.sqrt(np.clip(p, 0.0, None))
        w = thermal_noise(n, KT0 * self.settings.fs, self.settings.z0, rng)
        return np.fft.ifft(np.fft.fft(w) * shape)

    # -- simulation ------------------------------------------------------------
    def process(self, inputs):
        rng = self.settings.noise_rng()
        grid = self.data.f
        outs = {}
        for i in self.in_ports:
            for fc in inputs[str(i)].comps if str(i) in inputs else ():
                if self.settings.mode == "envelope" and not grid[0] * 0.999 <= fc <= grid[-1] * 1.001:
                    self.warn(f"{self.path.name} covers {grid[0] / 1e6:g} to {grid[-1] / 1e6:g} MHz; "
                              "carriers outside it use the end values")
        for o in self.out_ports:
            out = None
            for i in self.in_ports:
                sig = inputs.get(str(i))
                if sig is None:
                    continue
                out = sig.empty_like() if out is None else out
                for fc, x in sig.comps.items():
                    out.add(fc, self._filter(o, i, fc, x))
            if out is None:
                continue
            if rng is not None:
                for fc in list(out.comps):
                    out.comps[fc] = out.comps[fc] + self._noise(o, fc, out.n, rng)
            outs[str(o)] = out
        return outs


def _bulk_delay(f: np.ndarray, y: np.ndarray) -> float:
    """Average group delay, weighted towards where the response is strong."""
    if len(f) < 2:
        return 0.0
    w = np.abs(y[1:]) * np.abs(y[:-1])
    if not np.any(w > 0):
        return 0.0
    dphi = np.angle(y[1:] * np.conj(y[:-1]))
    return float(-np.sum(w * dphi) / (2 * np.pi * np.sum(w * np.diff(f))))


def assign_ports(blocks: dict[str, Block], ground: str) -> None:
    """Decide which S-parameter ports are inputs from what drives them.

    Other blocks have fixed outputs, so those are settled first; chains of
    S-parameter blocks are then resolved from the driven end onwards."""
    todo = {r: b for r, b in blocks.items() if isinstance(b, SParameters)}
    if not todo:
        return
    driven = {p.net for r, b in blocks.items() if r not in todo for p in b.element.pins
              if b.pin_role(p.name) == OUT and p.net != ground}

    def nets(b):
        return {int(p.name): p.net for p in b.element.pins if b.pin_role(p.name) != REF and p.net != ground}

    for ref in list(todo):
        b = todo[ref]
        if b.has("inputs"):
            b.set_inputs({int(x) for x in b.text("inputs").replace(",", " ").split()})
            driven |= {net for k, net in nets(b).items() if k not in b.in_ports}
            del todo[ref]
    while todo:
        def waiting(ref):  # undriven ports that another unresolved block could still drive
            mine = nets(todo[ref])
            others = {n for r, b in todo.items() if r != ref for n in nets(b).values()}
            return (not any(n in driven for n in mine.values()), sum(n in others and n not in driven
                                                                     for n in mine.values()))
        ref = min(todo, key=waiting)
        b = todo.pop(ref)
        mine = nets(b)
        inputs = {k for k, net in mine.items() if net in driven} or {1}
        if b.n_ports > 1 and len(inputs) == b.n_ports:
            b.warn("every port is driven, so it has no output; set inputs to choose")
        b.set_inputs(inputs)
        driven |= {net for k, net in mine.items() if k not in inputs}


for _n in range(1, 9):
    register(f"sparam{_n}")(type(f"SParameters{_n}", (SParameters,), {
        "n_ports": _n, "ports": {"1": IN, **{str(_k): OUT for _k in range(2, _n + 1)}}}))
