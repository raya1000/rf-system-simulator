"""Analog modulators and demodulators.

Message (baseband) signals live in a net's ``fc = 0`` component; their real
part is the message, in volts. Modulators put an RF carrier on their output
at ``fc`` with carrier ``power`` in dBm. Demodulators pick the carrier at
``fc`` (or the strongest one), take its complex envelope relative to fc, and
write the recovered message to the ``fc = 0`` component of their output.

In direct passband mode the RF is itself in the ``fc = 0`` component; the
demodulators then form the analytic signal with a Hilbert FIR first.
"""

from __future__ import annotations

import numpy as np

from ..dsp import Analytic
from ..signal import Signal, thermal_noise
from ..units import KT0, dbm_to_vpeak
from .base import IN, OUT, Block, register


class Modulator(Block):
    ports = {"in": IN, "out": OUT}
    defaults = {"power": 0.0, "index": 1.0, "phase": 0.0}

    def frequencies(self):
        return [self.num("fc")]

    def message(self, inputs) -> np.ndarray:
        sig = inputs.get("in")
        if sig is None or 0.0 not in sig.comps:
            return np.zeros(self.n)
        if any(k > 0 for k in sig.comps):
            self.warn("input carries RF carriers; only its baseband part modulates")
        return sig.comps[0.0].real

    def carrier_amplitude(self) -> complex:
        return dbm_to_vpeak(self.num("power"), self.settings.z0) * np.exp(1j * np.deg2rad(self.num("phase")))

    def envelope(self, m: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process(self, inputs):
        s = self.settings
        out = Signal(s.fs, self.n, s.z0, self.t0)
        x = self.envelope(self.message(inputs))
        rng = s.noise_rng()
        if rng is not None:
            x = x + thermal_noise(self.n, KT0 * s.fs, s.z0, rng)
        out.add(self.num("fc"), x)
        return {"out": out}


@register("am_mod")
class AMModulator(Modulator):
    """Double-sideband AM with carrier: A (1 + index * m)."""

    def envelope(self, m):
        return self.carrier_amplitude() * (1.0 + self.num("index") * m)


@register("dsb_mod")
class DSBModulator(Modulator):
    """Suppressed-carrier DSB: A * index * m. ``power`` is the level for m = 1."""

    def envelope(self, m):
        return self.carrier_amplitude() * self.num("index") * m


@register("ssb_mod")
class SSBModulator(Modulator):
    """Phasing-method SSB: A * index * (m +/- j H{m}). ``sideband`` usb or lsb.

    The Hilbert FIR delays the output by half its length (``f_low`` sets its
    low-frequency limit, default 100 Hz)."""

    defaults = {**Modulator.defaults, "sideband": "usb", "f_low": 100.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._analytic = None

    def envelope(self, m):
        if self._analytic is None:
            self._analytic = Analytic(self.settings.fs, self.num("f_low"))
        a = self._analytic(m)
        if self.text("sideband").lower().startswith("l"):
            a = np.conj(a)
        return self.carrier_amplitude() * self.num("index") * a


@register("fm_mod")
class FMModulator(Modulator):
    """FM: phase advances 2 pi * deviation * m per second. ``deviation`` in Hz per volt."""

    defaults = {**Modulator.defaults, "deviation": 5e3}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._phase = 0.0

    def envelope(self, m):
        step = 2 * np.pi * self.num("deviation") * m / self.settings.fs
        phi = self._phase + np.cumsum(step) - step  # phase at the start of each sample
        self._phase = float(phi[-1] + step[-1]) if len(m) else self._phase
        return self.carrier_amplitude() * np.exp(1j * phi)


@register("pm_mod")
class PMModulator(Modulator):
    """PM: phase = sensitivity * m. ``sensitivity`` in rad per volt."""

    defaults = {**Modulator.defaults, "sensitivity": 1.0}

    def envelope(self, m):
        return self.carrier_amplitude() * np.exp(1j * self.num("sensitivity") * m)


class Demodulator(Block):
    ports = {"in": IN, "out": OUT}
    defaults = {"gain": 1.0, "f_low": 100.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._analytic = None

    def carrier(self, sig: Signal) -> np.ndarray:
        """Complex envelope of the input relative to ``fc`` (or the strongest carrier)."""
        fc = self.num("fc") if self.has("fc") else sig.strongest()
        if fc is None:
            return np.zeros(self.n, dtype=complex)
        k = sig.key_for(fc)
        if k not in sig.comps:
            self.warn(f"no signal near {fc:g} Hz at the input")
            return np.zeros(self.n, dtype=complex)
        x = sig.comps[k]
        if k == 0.0:
            if fc == 0.0:
                return x
            if self._analytic is None:
                self._analytic = Analytic(sig.fs, self.num("f_low"))
            return self._analytic(x.real) * np.exp(-2j * np.pi * fc * sig.t)
        return x * np.exp(2j * np.pi * (k - fc) * sig.t)

    def detect(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def process(self, inputs):
        sig = inputs["in"]
        out = sig.empty_like()
        out.add(0.0, self.num("gain") * self.detect(self.carrier(sig)))
        return {"out": out}


@register("envelope_det")
class EnvelopeDetector(Demodulator):
    """Ideal envelope (AM) detector: output = gain * |envelope|, volts peak. Keeps the DC."""

    def detect(self, z):
        return np.abs(z)


@register("product_det")
class ProductDetector(Demodulator):
    """Coherent / BFO detector: output = gain * Re{envelope * e^(-j phase)}.

    ``fc`` is the BFO or reference frequency; an offset from the carrier shifts
    the recovered audio, as in a real SSB receiver."""

    defaults = {**Demodulator.defaults, "phase": 0.0}

    def detect(self, z):
        return np.real(z * np.exp(-1j * np.deg2rad(self.num("phase"))))


@register("fm_det")
class FMDetector(Demodulator):
    """Frequency discriminator: output = gain * (instantaneous frequency - fc) / deviation.

    ``deviation`` in Hz per volt of output (default 1, giving volts = Hz)."""

    defaults = {**Demodulator.defaults, "deviation": 1.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._last = None

    def detect(self, z):
        prev = self._last if self._last is not None else (z[0] if len(z) else 1.0)
        both = np.concatenate([[prev], z])
        dphi = np.angle(both[1:] * np.conj(both[:-1]))
        if len(z):
            self._last = z[-1]
        return dphi * self.settings.fs / (2 * np.pi) / self.num("deviation")


@register("pm_det")
class PMDetector(Demodulator):
    """Phase detector: output = gain * unwrapped phase / sensitivity (rad per volt)."""

    defaults = {**Demodulator.defaults, "sensitivity": 1.0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._phase = None

    def detect(self, z):
        ang = np.angle(z)
        if not len(ang):
            return ang
        start = self._phase if self._phase is not None else float(ang[0])
        steps = np.angle(np.exp(1j * np.diff(np.concatenate([[start], ang]))))
        ph = start + np.cumsum(steps)
        self._phase = float(ph[-1])
        return ph / self.num("sensitivity")
