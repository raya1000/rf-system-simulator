"""Multi-carrier complex-envelope signal.

A signal on a net is a set of components. Each component is a carrier
frequency ``fc`` and a complex envelope ``x[n]`` sampled at ``fs``. The real
voltage on the net is

    v(t) = Re{ sum_k x_k(t) * exp(j 2 pi fc_k t) }

with ``x`` in volts peak and ``t`` measured from the start of the run. Power
is referred to the net impedance ``z0``.

Carriers closer together than ``MERGE_FRACTION * fs`` share one envelope: the
newcomer is frequency-shifted onto the existing carrier. Everything below
``MERGE_FRACTION * fs`` lives in the baseband component at ``fc = 0``, whose
real part is the signal. Because closely spaced tones share an envelope,
in-band intermodulation between them comes out of the envelope math directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .units import KT0, watts_to_dbm

FREQ_RESOLUTION = 1e-3  # Hz; carrier keys are rounded to this
MERGE_FRACTION = 0.4  # carriers within this fraction of fs share an envelope


def _round(fc: float) -> float:
    return round(fc / FREQ_RESOLUTION) * FREQ_RESOLUTION


@dataclass
class Signal:
    fs: float
    n: int
    z0: float = 50.0
    t0: float = 0.0  # start time of this record or frame, s
    comps: dict[float, np.ndarray] = field(default_factory=dict)

    @property
    def t(self) -> np.ndarray:
        return self.t0 + np.arange(self.n) / self.fs

    @property
    def merge_span(self) -> float:
        return MERGE_FRACTION * self.fs

    def empty_like(self) -> "Signal":
        return Signal(self.fs, self.n, self.z0, self.t0)

    def key_for(self, fc: float) -> float:
        """Carrier key that a component at ``fc`` (>= 0) lands on."""
        fc = abs(fc)
        span = self.merge_span
        if fc < span:
            return 0.0
        best = None
        for k in self.comps:
            if k > 0 and abs(k - fc) < span and (best is None or abs(k - fc) < abs(best - fc)):
                best = k
        return best if best is not None else _round(fc)

    def add(self, fc: float, x: np.ndarray | complex) -> float:
        """Add envelope ``x`` at carrier ``fc`` >= 0. Returns the key used."""
        if fc < 0:
            raise ValueError("add() takes fc >= 0; conjugate the envelope for negative frequencies")
        x = np.broadcast_to(np.asarray(x, dtype=complex), (self.n,)).copy()
        k = self.key_for(fc)
        if abs(fc - k) > FREQ_RESOLUTION:
            x = x * np.exp(2j * np.pi * (fc - k) * self.t)
        if k in self.comps:
            self.comps[k] = self.comps[k] + x
        else:
            self.comps[k] = x
        return k

    def merge(self, other: "Signal", gain: complex = 1.0) -> None:
        for fc, x in other.comps.items():
            self.add(fc, gain * x)

    def scaled(self, gain: complex) -> "Signal":
        out = self.empty_like()
        out.merge(self, gain)
        return out

    def power_w(self, fc: float) -> float:
        """Total power of the carrier group that ``fc`` belongs to."""
        k = self.key_for(fc)
        x = self.comps.get(k)
        if x is None:
            return 0.0
        if k == 0.0:
            return float(np.mean(x.real**2) / self.z0)
        return float(np.mean(np.abs(x) ** 2) / (2.0 * self.z0))

    def power_dbm(self, fc: float) -> float:
        return watts_to_dbm(self.power_w(fc))

    def table(self) -> list[tuple[float, float]]:
        """Components as ``(fc, dBm)``, strongest first."""
        rows = [(fc, self.power_dbm(fc)) for fc in self.comps]
        return sorted(rows, key=lambda r: r[1], reverse=True)

    def strongest(self) -> float | None:
        rows = self.table()
        return rows[0][0] if rows else None

    def passband(self, t: np.ndarray) -> np.ndarray:
        """Rebuild the real RF voltage at absolute times ``t`` (envelopes held per sample)."""
        t = np.asarray(t, dtype=float)
        idx = np.clip(np.floor((t - self.t0) * self.fs).astype(int), 0, self.n - 1)
        v = np.zeros(len(idx))
        for fc, x in self.comps.items():
            v += np.real(x[idx] * np.exp(2j * np.pi * fc * t))
        return v


def thermal_noise(n: int, power_w: float, z0: float, rng: np.random.Generator) -> np.ndarray:
    """Complex Gaussian envelope noise carrying ``power_w`` watts into ``z0``."""
    sigma = np.sqrt(z0 * power_w)
    return sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def add_input_noise(sig: Signal, nf_db: float, rng: np.random.Generator | None) -> Signal:
    """Add input-referred noise (F - 1) k T0 over the envelope bandwidth to every component."""
    if rng is None or nf_db <= 0 or not sig.comps:
        return sig
    f_lin = 10.0 ** (nf_db / 10.0)
    p = (f_lin - 1.0) * KT0 * sig.fs
    out = sig.scaled(1.0)
    for fc in list(out.comps):
        out.comps[fc] = out.comps[fc] + thermal_noise(sig.n, p, sig.z0, rng)
    return out
