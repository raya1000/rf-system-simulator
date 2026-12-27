"""Digital modulator, demodulator (measurement receiver) and channel blocks."""

from __future__ import annotations

import dataclasses
import zlib

import numpy as np

from .. import digital as dg
from ..dsp import Delay
from ..signal import Signal, thermal_noise
from ..units import KT0, dbm_to_vpeak, parse_value
from .base import IN, OUT, Block, register
from .modulation import Demodulator

SHAPING_PARAMS = ("scheme", "symbol_rate", "pulse", "alpha", "span", "bt", "h", "data", "data_seed")


class DigitalParams:
    """Shared reading of the scheme and shaping parameters."""

    choices = {"scheme": tuple(dg.SCHEMES), "data": dg.DATA_PATTERNS}

    def scheme(self) -> dg.Scheme:
        return dg.scheme(self.text("scheme"))

    def shaping(self) -> dg.Shaping:
        sch = self.scheme()
        d = dg.SCHEME_DEFAULTS[sch.name]
        pulse = self.text("pulse", "") or d["pulse"]
        span = int(self.num("span", 16 if pulse == "rrc" else 4))
        return dg.Shaping(sch, pulse, self.num("alpha", 0.35), span,
                          self.num("bt", d.get("bt", 0.3)), self.num("h", d.get("h", 1.0)))

    def symbol_rate(self) -> float:
        return self.num("symbol_rate", 1200.0)

    def data(self) -> tuple[str, int]:
        return self.text("data"), int(self.num("data_seed", 1))


class DataInput:
    """Data bits for a block, from a built-in pattern or from the baseband voltage at ``in``."""

    data_defaults = {"data": "prbs15", "threshold": 0.5, "data_delay": 0.0}
    _sampler: dg.BitSampler | None = None  # set when the data are external

    def open_data(self, bit_rate: float) -> float:
        """Get ready to read ``bit_rate`` bit/s. Returns the time at which bit 0 starts."""
        if not self.external():
            return 0.0
        fs, delay = self.settings.fs, self.num("data_delay")
        if delay < 0:
            raise ValueError(f"{self.refdes}: data_delay cannot be negative")
        self._sampler = dg.BitSampler(fs, bit_rate, delay, self.num("threshold"))
        if fs / bit_rate < 2:
            self.warn(f"only {fs / bit_rate:.2f} samples per bit at the data input; 2 or more advised")
        return delay

    def external(self) -> bool:
        return self.text("data").lower() == dg.EXTERNAL

    def unused_inputs(self):
        return () if self.external() else ("in",)

    def read_data(self, inputs) -> None:
        """Take this frame's bits from the data input, if it is in use."""
        if self._sampler is None:
            return
        s = self.settings
        sig = inputs.get("in")
        if sig is None or 0.0 not in sig.comps:
            self.warn("data is external, but there is no baseband signal at pin in; every bit is 0")
            return
        if any(k > 0 for k in sig.comps):
            self.warn("the data input carries RF carriers; only its baseband part is read")
        self._sampler.feed(round(self.t0 * s.fs), sig.comps[0.0].real)
        if self.t0 * s.fs + self.n >= s.n - 0.5 and self._sampler.problem():
            self.warn(self._sampler.problem())

    def bits(self, n: int) -> np.ndarray:
        """The first ``n`` data bits."""
        if self._sampler:
            return self._sampler.bits(n)
        return dg.data_bits(self.text("data"), n, int(self.num("data_seed", 1)))


@register("dig_mod")
class DigitalModulator(DataInput, DigitalParams, Block):
    """Digital modulator with a built-in data source or an external data input.

    ``scheme``: bpsk, qpsk, 8psk, 16qam, 64qam, ook, 2fsk, 4fsk, msk, gmsk, gfsk.
    ``power`` is the average power in dBm at carrier ``fc``. ``data`` is
    prbs7/9/11/15/20/23/31, random or external. Shaping: ``pulse`` (rrc or rect for
    linear schemes, rect or gauss for FSK), ``alpha``, ``span``, ``bt``, and
    modulation index ``h`` for FSK (deviation of the outer tone = h Rs/2 x 3 for 4FSK).

    With ``data`` external the bits come from the baseband voltage at ``in``: 1 above
    ``threshold`` volts, 0 below, first bit first (the most significant of its symbol).
    The bit rate is ``symbol_rate`` x bits per symbol and bit 0 starts at ``data_delay``.
    A symbol is sent once all its bits are in, so the output is one symbol later than with
    built-in data. Otherwise ``in`` is ignored and may be left open.
    """

    ports = {"in": IN, "out": OUT}
    choices = {**DigitalParams.choices, "data": (*dg.DATA_PATTERNS, dg.EXTERNAL)}
    defaults = {"scheme": "qpsk", "power": 0.0, "fc": 10e6, "phase": 0.0, **DataInput.data_defaults}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        sch = self.scheme()
        rs = self.symbol_rate()
        # when symbol 0 starts, s: external data must be in before they are sent
        self._start = self.open_data(rs * sch.bits) + (1 / rs if self.external() else 0.0)
        self.synth = dg.Synthesizer(self.shaping(), rs, lambda kmax: sch.points[self.labels(sch, kmax)])
        if settings.fs / self.symbol_rate() < 4:
            self.warn(f"only {settings.fs / self.symbol_rate():.2f} samples per symbol; 4 or more advised")

    def labels(self, sch: dg.Scheme, kmax: int) -> np.ndarray:
        """Symbols 0..kmax of the data sent, as bit labels of ``sch``."""
        return dg.bits_to_labels(self.bits((kmax + 1) * sch.bits), sch.bits)

    def frequencies(self):
        return [self.num("fc")]

    def process(self, inputs):
        s = self.settings
        self.read_data(inputs)
        out = Signal(s.fs, self.n, s.z0, self.t0)
        amp = dbm_to_vpeak(self.num("power"), s.z0) * np.exp(1j * np.deg2rad(self.num("phase")))
        # times from whole sample numbers, so frames reproduce a single run exactly
        t = (round(self.t0 * s.fs) + np.arange(self.n)) / s.fs
        x = amp * self.synth.envelope(t - self._start)
        rng = s.noise_rng()
        if rng is not None:
            x = x + thermal_noise(self.n, KT0 * s.fs, s.z0, rng)
        out.add(self.num("fc"), x)
        return {"out": out}


@register("dig_demod")
class DigitalDemodulator(DigitalParams, Demodulator):
    """Measurement receiver for ``dig_mod`` signals (like a vector signal analyser).

    Scheme and shaping parameters left blank are copied from the ``dig_mod``
    upstream; with external data the reference is the bits it read. ``fc`` picks the carrier (default: the strongest). Timing,
    carrier phase and frequency come from the record itself with the known
    data as reference (ideal, data-aided synchronisation; no tracking loops).
    Results: EVM, frequency offset, BER, constellation and eye. The output
    pin carries the recovered data as 0/1 V NRZ.
    """

    defaults = {"scheme": "qpsk", "data": "prbs15", "f_low": 100.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._buf: list[np.ndarray] = []
        self._full: Signal | None = None
        self.measurement: dg.Measurement | None = None
        self._modulator: DigitalModulator | None = None  # the nearest one upstream

    def link(self, graph) -> None:
        """Copy unset scheme parameters from the nearest dig_mod upstream."""
        self.element = dataclasses.replace(self.element, props=dict(self.element.props))
        net = self.pin_net("in")
        seen = set()
        while net in graph.driver and net not in seen:
            seen.add(net)
            ref, _ = graph.driver[net]
            blk = graph.blocks[ref]
            if isinstance(blk, DigitalModulator):
                self._modulator = blk
                for name in SHAPING_PARAMS:
                    if not self.has(name) and blk.has(name):
                        self.element.props[name] = blk.element.props[name]
                        self.copied_from = ref
                return
            ins = [p.net for p in blk.element.pins if blk.pin_role(p.name) == IN]
            if not ins:
                return
            net = ins[0]

    def _sent_labels(self):
        """The known data to compare with: kmax -> bit labels of symbols 0..kmax."""
        sch, (data, seed) = self.scheme(), self.data()
        if data.lower() != dg.EXTERNAL:
            return dg.symbol_source(sch, data, seed)[1]
        if self._modulator is None:
            raise ValueError(f"{self.refdes}: external data needs a dig_mod upstream to compare with")
        return lambda kmax: self._modulator.labels(sch, kmax)

    def process(self, inputs):
        s = self.settings
        sig = inputs["in"]
        self._buf.append(self.carrier(sig))
        last = self.t0 * s.fs + self.n >= s.n - 0.5
        out = sig.empty_like()
        if not last:
            out.add(0.0, np.zeros(self.n))
            return {"out": out}
        z = np.concatenate(self._buf)
        self._buf = []
        start = int(round(s.settle * s.fs))
        labels = self._sent_labels()
        self.measurement, data = dg.receive(z, s.fs, self.symbol_rate(), self.shaping(), labels, start, self.refdes)
        if not self.measurement.ok:
            self.warn(self.measurement.note)
        full = Signal(s.fs, len(z), s.z0, 0.0)
        full.add(0.0, data)
        if len(z) != self.n:
            self._full = full
        out.add(0.0, data[-self.n:])
        return {"out": out}

    def finish(self) -> dict[str, Signal]:
        """Whole-record output when the run used frames."""
        return {"out": self._full} if self._full is not None else {}


def _paths(text: str) -> list[tuple[float, float]]:
    """``"0:0, 200u:-6"`` -> [(delay s, gain dB), ...]."""
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            d, g = part.split(":")
            out.append((parse_value(d), parse_value(g)))
    return out


@register("channel")
class Channel(Block):
    """Propagation channel: loss, AWGN, frequency offset, multipath and fading.

    ``loss`` dB; with thermal noise on, the loss adds kT0 (1 - 1/L) like a pad.
    Extra noise: ``ebn0`` (dB, with ``bit_rate``) or ``cn0`` (dB-Hz),
    set against the input power measured in the first frame. Channel noise is
    an impairment, so it is added even when thermal noise is off.
    ``freq_offset`` Hz (Doppler or oscillator error), ``phase`` degrees.
    ``paths``: "delay:gain_dB, ..." for static multipath (delays rounded to
    whole samples); ``fading`` none, rayleigh or rician on every path, with
    ``doppler`` (max Doppler, Hz) and ``k_factor`` (Rician, dB).
    """

    ports = {"in": IN, "out": OUT}
    defaults = {"loss": 0.0, "freq_offset": 0.0, "phase": 0.0, "doppler": 1.0, "k_factor": 6.0,
                "fading": "none", "paths": "", "bit_rate": 0.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        base = zlib.crc32(self.refdes.encode())
        self._rng = np.random.default_rng([settings.seed, base])
        paths = _paths(self.text("paths")) or [(self.num("delay", 0.0), 0.0)]
        self._paths = []
        for i, (dly, gdb) in enumerate(paths):
            ns = int(round(dly * settings.fs))
            if dly and abs(ns - dly * settings.fs) > 0.05:
                self.warn(f"path delay {dly:g} s rounded to {ns} samples")
            r = np.random.default_rng([settings.seed, base, i + 1])
            self._paths.append({"samples": ns, "delay": dly, "gain": 10 ** (gdb / 20), "delays": {},
                                "fade": self._fader(r)})
        self._n0 = None  # noise density, W/Hz, fixed after the first frame

    def _fader(self, r):
        kind = self.text("fading").lower()
        if kind in ("", "none"):
            return None
        if kind not in ("rayleigh", "rician"):
            raise ValueError(f"{self.refdes}: fading must be none, rayleigh or rician")
        n = 32
        alpha = r.uniform(0, 2 * np.pi, n)
        phi = r.uniform(0, 2 * np.pi, n)
        fd = self.num("doppler")
        k = 10 ** (self.num("k_factor") / 10) if kind == "rician" else 0.0
        theta0 = r.uniform(0, 2 * np.pi)

        def h(t):
            scat = np.exp(1j * (2 * np.pi * fd * t[:, None] * np.cos(alpha)[None, :] + phi[None, :])).sum(axis=1)
            scat /= np.sqrt(n)
            los = np.exp(2j * np.pi * fd * np.cos(theta0) * t)
            return np.sqrt(k / (k + 1)) * los + np.sqrt(1 / (k + 1)) * scat

        return h

    def _power_gain(self) -> float:
        """Average power gain: loss and path gains (fading averages to 1)."""
        return 10 ** (-self.num("loss") / 10) * sum(p["gain"] ** 2 for p in self._paths)

    def budget_gain_db(self) -> float:
        return 10 * np.log10(self._power_gain())

    def nf_db(self, f):
        return max(0.0, -self.budget_gain_db())

    def process(self, inputs):
        s = self.settings
        sig = inputs["in"]
        out = sig.empty_like()
        t = sig.t
        g = 10 ** (-self.num("loss") / 20) * np.exp(1j * np.deg2rad(self.num("phase")))
        rot = np.exp(2j * np.pi * self.num("freq_offset") * t)
        for fc, x in sig.comps.items():
            y = np.zeros(sig.n, dtype=complex)
            for p in self._paths:
                if fc not in p["delays"]:
                    p["delays"][fc] = Delay(p["samples"])
                xd = p["delays"][fc](x) * p["gain"] * np.exp(-2j * np.pi * fc * p["delay"])
                if p["fade"] is not None:
                    xd = xd * p["fade"](t)
                y += xd
            out.comps[fc] = g * y * (rot if fc else 1.0)
        if self._n0 is None:
            self._n0 = self._noise_density(sig, self._power_gain())
        rng = s.noise_rng()
        gp = self._power_gain()
        if rng is not None and gp < 1:
            # a lossy path at T0 brings the noise floor back up to kT0, like a pad
            for fc in out.comps:
                out.comps[fc] = out.comps[fc] + thermal_noise(sig.n, KT0 * (1 - gp) * s.fs, s.z0, rng)
        if self._n0:
            for fc in list(out.comps) or [0.0]:
                if fc not in out.comps:
                    out.comps[fc] = np.zeros(sig.n, dtype=complex)
                out.comps[fc] = out.comps[fc] + thermal_noise(sig.n, self._n0 * s.fs, s.z0, self._rng)
        return {"out": out}

    def _noise_density(self, sig: Signal, power_gain: float) -> float:
        if self.has("cn0"):
            ratio = 10 ** (self.num("cn0") / 10)
        elif self.has("ebn0"):
            rb = self.num("bit_rate")
            if rb <= 0:
                raise ValueError(f"{self.refdes}: ebn0 needs bit_rate (bits per second)")
            ratio = 10 ** (self.num("ebn0") / 10) * rb
        else:
            return 0.0
        fc = sig.strongest()
        c = sig.power_w(fc) * power_gain if fc is not None else 0.0
        if c <= 0:
            self.warn("no input signal to set the noise level against")
            return 0.0
        return c / ratio
