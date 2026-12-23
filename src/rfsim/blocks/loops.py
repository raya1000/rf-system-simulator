"""Feedback loops: phase-locked loop and automatic gain control.

A loop feeds its output back within one sample, which the block graph cannot
do between blocks, so each loop is one block that steps through the record
sample by sample. State carries across frames.

Both have a ``ctrl`` output with the loop's control voltage in the baseband
component, for plots and for uses such as FM demodulation or an S-meter.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

from ..dsp import Analytic
from ..signal import Signal, add_input_noise, thermal_noise
from ..units import KT0, dbm_to_vpeak, dbm_to_watts
from .base import IN, OUT, Block, register


@dataclass
class LoopStatus:
    """How a loop behaved: numbers for sweeps, and one line for the report."""

    text: str
    values: dict[str, float] = field(default_factory=dict)


def loop_gains(bw: float, damping: float, fs: float) -> tuple[float, float]:
    """Proportional and integral gain per sample of a second-order type 2 loop with
    one-sided noise bandwidth ``bw`` (Hz), for a detector gain of 1 per radian."""
    theta = bw / fs / (damping + 1 / (4 * damping))
    d = 1 + 2 * damping * theta + theta**2
    return 4 * damping * theta / d, 4 * theta**2 / d


@register("pll")
class PhaseLockedLoop(Block):
    """Second-order PLL. ``out`` is its VCO; ``ctrl`` its tuning voltage.

    ``fc`` is the nominal input frequency (blank: the strongest carrier in the
    first frame). The VCO runs at ``fc * n / r``, so ``n`` and ``r`` make it a
    frequency synthesizer. ``bw`` is the loop noise bandwidth in Hz.

    ``detector``: ``pfd`` (phase-frequency, acquires from any offset),
    ``mixer`` (sine characteristic, limited pull-in), ``bpsk`` or ``qpsk``
    (Costas loops that recover a suppressed carrier, with 2 or 4 lock phases).

    ``range`` limits how far the VCO can be pulled (Hz), ``kvco`` scales ``ctrl``
    (Hz per volt), so ``ctrl`` is demodulated FM. ``power`` and ``phase`` set the
    output. ``pn`` (dBc/Hz at
    ``pn_offset``, falling 20 dB per decade) is the free-running VCO's phase noise.
    """

    ports = {"in": IN, "out": OUT, "ctrl": OUT}
    aux_ports = ("ctrl",)
    regenerates = True
    defaults = {"bw": 100.0, "damping": 0.707, "detector": "pfd", "n": 1, "r": 1, "power": 7.0, "phase": 0.0,
                "kvco": 1e3, "range": float("inf"), "pn_offset": 10e3}
    # detector -> (symmetry order, lock indicator threshold)
    DETECTORS = {"pfd": (1, 0.5), "mixer": (1, 0.5), "bpsk": (2, 0.5), "qpsk": (4, 0.25)}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self.detector = self.text("detector").lower()
        if self.detector not in self.DETECTORS:
            raise ValueError(f"{self.refdes}: detector must be one of {', '.join(self.DETECTORS)}")
        self.ratio_n, self.ratio_r = self.num("n"), self.num("r")
        if self.ratio_n <= 0 or self.ratio_r <= 0:
            raise ValueError(f"{self.refdes}: n and r must be positive")
        if self.detector in ("bpsk", "qpsk") and self.ratio_r != 1:
            raise ValueError(f"{self.refdes}: a {self.detector} detector needs r = 1")
        if self.num("bw") <= 0 or self.num("damping") <= 0:
            raise ValueError(f"{self.refdes}: bw and damping must be positive")
        if settings.mode == "passband":
            raise ValueError(f"{self.refdes}: the PLL runs in envelope mode only")
        self.k1, self.k2 = loop_gains(self.num("bw"), self.num("damping"), settings.fs)
        if self.num("bw") > 0.05 * settings.fs:
            self.warn(f"loop bandwidth {self.num('bw'):g} Hz is large for fs = {settings.fs:g} Hz; "
                      "raise fs to 20 times the bandwidth or more")
        self.f_in = self.num("fc") if self.has("fc") else None
        self._rng = np.random.default_rng([settings.seed, zlib.crc32(self.refdes.encode())])
        self._pn_step = 0.0  # rms phase step per sample of the free-running VCO, rad
        if self.has("pn") and settings.noise:
            # L(f) = L0 fo^2 / f^2 is the spectrum of a random walk in phase
            self._pn_step = 2 * math.pi * self.num("pn_offset") * math.sqrt(
                10 ** (self.num("pn") / 10) / settings.fs)
        self._theta = 0.0  # VCO phase / n, less its nominal rotation, rad
        self._integ = 0.0
        self._slips = 0
        self._last_in = None  # unwrapped input phase, rad
        self._power = 0.0  # running mean input power for the Costas detectors
        self._ema = [np.zeros(1), np.zeros(1)]
        self._was_locked = False
        self._lock_time = math.nan
        self._unlocks = 0
        self._track: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # phase error, input power, VCO offset
        self.loop_status: LoopStatus | None = None

    def frequencies(self):
        return [self.f_in * self.ratio_n / self.ratio_r] if self.f_in else []

    def _input(self, sig: Signal) -> np.ndarray:
        """Input envelope relative to the nominal input frequency."""
        if self.f_in is None:
            self.f_in = sig.strongest()
            if not self.f_in:
                raise ValueError(f"{self.refdes}: no carrier at the input to lock to; set fc")
        k = sig.key_for(self.f_in)
        x = sig.comps.get(k)
        if x is None or k == 0.0:
            self.warn(f"no carrier near {self.f_in:g} Hz at the input")
            return np.zeros(self.n, dtype=complex)
        return x * np.exp(2j * np.pi * (k - self.f_in) * sig.t)

    def process(self, inputs):
        s = self.settings
        sig = inputs["in"]
        x = self._input(sig)
        steps = self._pn_step * self._rng.standard_normal(self.n) / self.ratio_n if self._pn_step else np.zeros(self.n)
        theta, freq = self._run(x, steps)

        amp = dbm_to_vpeak(self.num("power"), s.z0)
        vco = amp * np.exp(1j * (self.ratio_n * theta + np.deg2rad(self.num("phase"))))
        rng = s.noise_rng()
        if rng is not None:
            vco = vco + thermal_noise(self.n, KT0 * s.fs, s.z0, rng)
        out, ctrl = sig.empty_like(), sig.empty_like()
        out.add(self.f_in * self.ratio_n / self.ratio_r, vco)
        ctrl.add(0.0, freq / self.num("kvco"))
        self._watch_lock(x, theta, freq)
        return {"out": out, "ctrl": ctrl}

    def _run(self, x: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step the loop. Returns the divided VCO phase and the VCO's offset in Hz."""
        k1, k2, det = self.k1, self.k2, self.detector
        to_hz = self.settings.fs * self.ratio_n / (2 * math.pi)
        limit = self.num("range") / to_hz
        th, integ, power = self._theta, self._integ, self._power
        theta, rate = np.empty(len(x)), np.empty(len(x))
        noise = steps.tolist()
        if det in ("pfd", "mixer"):
            phase = np.angle(x)
            if self._last_in is None:
                self._last_in = float(phase[0]) if len(phase) else 0.0
            phase = np.unwrap(np.concatenate([[self._last_in], phase]))[1:]
            self._last_in = float(phase[-1])
            phase = (phase / self.ratio_r).tolist()
            present = (np.abs(x) > 0).tolist()
            slips, turn = self._slips, 2 * math.pi
            for i, p in enumerate(phase):
                e = p - th
                if not present[i]:
                    e = 0.0
                elif det == "mixer":
                    e = math.sin(e)
                else:
                    e -= turn * slips
                    while e > turn:  # a phase-frequency detector slips whole cycles
                        slips += 1
                        e -= turn
                    while e < -turn:
                        slips -= 1
                        e += turn
                integ = min(limit, max(-limit, integ + k2 * e))
                step = min(limit, max(-limit, integ + k1 * e))
                theta[i], rate[i] = th, step
                th += step + noise[i]
            self._slips = slips
        else:
            decay = 1 - min(1.0, 2 * self.num("bw") / self.settings.fs)
            qpsk = det == "qpsk"
            for i, (re, im) in enumerate(zip(x.real.tolist(), x.imag.tolist())):
                c, sn = math.cos(th), math.sin(th)
                a, b = re * c + im * sn, im * c - re * sn  # I and Q after the VCO
                now = a * a + b * b
                power = now if power == 0.0 else decay * power + (1 - decay) * now
                if power == 0.0:
                    e = 0.0
                elif qpsk:
                    e = (b if a > 0 else -b) - (a if b > 0 else -a)
                    e /= math.sqrt(2 * power)
                else:
                    e = (b if a > 0 else -b) / math.sqrt(power)
                integ = min(limit, max(-limit, integ + k2 * e))
                step = min(limit, max(-limit, integ + k1 * e))
                theta[i], rate[i] = th, step
                th += step + noise[i]
        self._theta, self._integ, self._power = th, integ, power
        return theta, rate * to_hz

    def _watch_lock(self, x, theta, freq) -> None:
        """Lock indicator: the mean direction of the detector's phase, over 1 / bw."""
        s = self.settings
        m, threshold = self.DETECTORS[self.detector]
        mag2 = np.abs(x) ** 2
        if self.ratio_r != 1:
            # the divided input phase needs the unwrapped phase, tracked in _run
            ph = np.unwrap(np.angle(x))
            ph += self._last_in - ph[-1]
            z = np.sqrt(mag2) * np.exp(1j * (ph / self.ratio_r - theta))
        else:
            z = x * np.exp(-1j * theta)
        unit = z / np.maximum(np.abs(z), 1e-300)
        pointer = unit**m * (-1 if m == 4 else 1)  # QPSK settles with its points on the diagonals
        a = min(1.0, self.num("bw") / s.fs)
        lead, self._ema[0] = sps.lfilter([a], [1, a - 1], mag2 * pointer.real, zi=self._ema[0])
        norm, self._ema[1] = sps.lfilter([a], [1, a - 1], mag2, zi=self._ema[1])
        t = self.t0 + np.arange(self.n) / s.fs
        locked = (lead > threshold * norm) & (norm > 0) & (t >= 1 / self.num("bw"))
        change = np.flatnonzero(np.diff(np.concatenate([[self._was_locked], locked]).astype(int)))
        for i in change:
            if locked[i]:
                self._lock_time = float(t[i])
            else:
                self._unlocks += 1
        self._was_locked = bool(locked[-1])
        self._track.append((np.angle(pointer) / m, mag2, freq))
        if self.t0 * s.fs + self.n >= s.n - 0.5:
            self._finish()

    def _finish(self) -> None:
        s = self.settings
        err, weight, freq = (np.concatenate(c) for c in zip(*self._track))
        self._track = []
        f_out = self.f_in * self.ratio_n / self.ratio_r
        if not self._was_locked:
            offset = float(np.mean(freq[-max(1, int(s.fs / self.num("bw"))):]))
            self.loop_status = LoopStatus(f"{self.refdes} PLL: not locked at the end of the record "
                                          f"(VCO {offset:+.4g} Hz from {f_out / 1e6:.6f} MHz)",
                                          {"lock": math.nan, "phase_error": math.nan, "pull": offset})
            self.warn("the PLL is not locked at the end of the record")
            return
        # leave out acquisition: several loop time constants after lock was seen
        start = max(self._lock_time + 5 / self.num("bw"), s.settle)
        i = min(int(start * s.fs), max(0, len(err) - 16))
        offset = float(np.mean(freq[i:]))
        # weighted by input power, so the zero crossings of a modulated input do not dominate
        rms = float(np.degrees(np.sqrt(np.sum(weight[i:] * err[i:] ** 2) / max(np.sum(weight[i:]), 1e-300))))
        again = f", after losing lock {self._unlocks} time{'s' * (self._unlocks != 1)}" if self._unlocks else ""
        self.loop_status = LoopStatus(
            f"{self.refdes} PLL: locked at {self._lock_time * 1e3:.4g} ms{again}, VCO {(f_out + offset) / 1e6:.6f} MHz "
            f"({offset:+.4g} Hz), phase error {rms:.3g} deg rms",
            {"lock": self._lock_time, "phase_error": rms, "pull": offset})


@register("agc")
class AutomaticGainControl(Block):
    """Variable-gain amplifier that holds its output at ``level`` (dBm, average power).

    ``attack`` and ``decay`` are the loop time constants (s) when the output is
    too strong and too weak, ``hang`` holds the gain that long before it may rise.
    The gain stays between ``min_gain`` and ``max_gain`` dB and starts at the
    maximum. The detector sees the total power of every carrier on the net.
    ``ctrl`` is the gain in dB times ``slope`` (V per dB); ``nf`` the noise figure.
    """

    ports = {"in": IN, "out": OUT, "ctrl": OUT}
    aux_ports = ("ctrl",)
    defaults = {"level": -10.0, "attack": 1e-3, "decay": 50e-3, "hang": 0.0, "max_gain": 60.0, "min_gain": -20.0,
                "slope": 0.1, "nf": 0.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._lo, self._hi = (self.num(k) * math.log(10) / 20 for k in ("min_gain", "max_gain"))
        if self._lo > self._hi:
            raise ValueError(f"{self.refdes}: min_gain is above max_gain")
        for k in ("attack", "decay"):
            if self.num(k) <= 0:
                raise ValueError(f"{self.refdes}: {k} must be positive")
            if self.num(k) < 5 / settings.fs:
                self.warn(f"{k} = {self.num(k):g} s is under 5 samples; raise fs")
        self._g = self._hi  # ln of the voltage gain
        self._hold = 0  # samples left before the gain may rise
        self._analytic = None
        if settings.mode == "passband":
            # the RF is a real waveform here: take its power from the analytic signal, or the
            # loop would follow every RF cycle. The filter's delay stays well inside attack.
            f_low = min(max(5 / self.num("attack"), 10.0), settings.fs / 20)
            self._analytic = Analytic(settings.fs, f_low)
        self._seen: list[np.ndarray] = []
        self.loop_status: LoopStatus | None = None

    def nf_db(self, f):
        return self.num("nf")

    def budget_gain_db(self):
        """Mean gain after ``settle``; the start-up burst would skew a power ratio."""
        return self.loop_status.values["agc_gain"]

    def process(self, inputs):
        s = self.settings
        sig = add_input_noise(inputs["in"], self.num("nf"), s.noise_rng())
        power = np.zeros(self.n)
        for fc, x in sig.comps.items():
            if fc == 0.0 and self._analytic is None:
                power += x.real**2 / s.z0
            else:
                z = x if fc else self._analytic(x.real)
                power += np.abs(z) ** 2 / (2 * s.z0)
        g = self._run(power / dbm_to_watts(self.num("level")))
        gain = np.exp(g)
        out, ctrl = sig.empty_like(), sig.empty_like()
        for fc, x in sig.comps.items():
            out.add(fc, x * gain)
        g_db = g * 20 / math.log(10)
        ctrl.add(0.0, g_db * self.num("slope"))
        self._seen.append(g_db)
        if self.t0 * s.fs + self.n >= s.n - 0.5:
            self._finish()
        return {"out": out, "ctrl": ctrl}

    def _run(self, ratio: np.ndarray) -> np.ndarray:
        """Step the loop on input power over target power. Returns ln(gain)."""
        fs = self.settings.fs
        up, down = 1 / (fs * self.num("decay")), 1 / (fs * self.num("attack"))
        hang = int(round(self.num("hang") * fs))
        g, hold, lo, hi = self._g, self._hold, self._lo, self._hi
        out = np.empty(len(ratio))
        for i, r in enumerate(ratio.tolist()):
            out[i] = g
            level = r * math.exp(2 * g)  # output power over target power
            if level > 1:
                # rate set by the overshoot, but never past the target in one sample
                g -= min(0.5 * (level - 1) * down, 0.5 * math.log(level))
                hold = hang
            elif hold > 0:
                hold -= 1
            else:
                g += 0.5 * (1 - level) * up
            g = min(hi, max(lo, g))
        self._g, self._hold = g, hold
        return out

    def _finish(self) -> None:
        g = np.concatenate(self._seen)
        self._seen = []
        g = g[min(int(self.settings.settle * self.settings.fs), len(g) - 1):]
        mean, low, high = float(np.mean(g)), float(np.min(g)), float(np.max(g))
        at = ""
        if high >= self.num("max_gain") - 1e-9 and low >= self.num("max_gain") - 1e-6:
            at = ", at maximum: the input is too weak to reach the level"
        elif low <= self.num("min_gain") + 1e-9 and high <= self.num("min_gain") + 1e-6:
            at = ", at minimum: the input is too strong for the range"
        self.loop_status = LoopStatus(f"{self.refdes} AGC: gain {mean:.2f} dB on average, {low:.2f} to {high:.2f} dB{at}",
                                      {"agc_gain": mean, "agc_min": low, "agc_max": high})
