from __future__ import annotations

import math

import numpy as np

from ..nonlinear import coefficients, polynomial
from ..signal import add_input_noise
from ..units import db_to_voltage_ratio, dbm_to_vpeak
from .base import IN, OUT, REF, Block, register


def cubic_compression(x: np.ndarray, iip3_dbm: float, z0: float) -> np.ndarray:
    """Single-carrier first-zone cubic, y = x (1 - |x|^2 / A_ip3^2), held at its peak.

    Kept as a reference for tests; blocks use :func:`rfsim.nonlinear.polynomial`.
    """
    if not np.isfinite(iip3_dbm):
        return x
    a2 = dbm_to_vpeak(iip3_dbm, z0) ** 2
    mag = np.abs(x)
    x_sat = np.sqrt(a2 / 3.0)
    y = x * (1.0 - mag**2 / a2)
    over = mag > x_sat
    if np.any(over):
        y[over] = x[over] / mag[over] * x_sat * (2.0 / 3.0)
    return y


def saturation_amplitude(iip3_dbm: float, z0: float) -> float | None:
    if not math.isfinite(iip3_dbm):
        return None
    return dbm_to_vpeak(iip3_dbm, z0) / math.sqrt(3.0)


@register("attenuator")
class Attenuator(Block):
    ports = {"1": IN, "2": OUT, "gnd": REF}
    aliases = {"in": "1", "out": "2"}
    defaults = {"db": 0.0}

    def process(self, inputs):
        loss = self.num("db")
        # a matched pad at T0 has NF equal to its loss
        sig = add_input_noise(inputs["1"], loss, self.settings.noise_rng())
        return {"2": sig.scaled(db_to_voltage_ratio(-loss))}

    def nf_db(self, f):
        return self.num("db")


@register("rf_amp")
class Amplifier(Block):
    """Gain, NF and a polynomial nonlinearity from OIP3 (and OIP2 if given).

    Produces harmonics and intermodulation between every carrier on its input.
    """

    ports = {"in": IN, "out": OUT}
    defaults = {"gain": 0.0, "nf": 0.0, "oip3": float("inf"), "oip2": float("inf")}

    def iip3_dbm(self):
        return self.num("oip3") - self.num("gain")

    def iip2_dbm(self):
        return self.num("oip2") - self.num("gain")

    def nf_db(self, f):
        return self.num("nf")

    def max_harmonic(self):
        if math.isfinite(self.iip3_dbm()):
            return 3
        return 2 if math.isfinite(self.iip2_dbm()) else 1

    def process(self, inputs):
        s = self.settings
        sig = add_input_noise(inputs["in"], self.num("nf"), s.noise_rng())
        z0 = sig.z0
        coeffs = coefficients(db_to_voltage_ratio(self.num("gain")), self.iip3_dbm(), self.iip2_dbm(), z0)
        out = polynomial(sig, coeffs, s.fmax or math.inf, s.floor_dbm, saturation_amplitude(self.iip3_dbm(), z0))
        return {"out": out}


@register("combiner")
class Combiner(Block):
    """Power combiner: sums every input whose pin name starts with ``in``.

    ``loss`` (dB, default 0) applies to each input path; a matched two-way
    Wilkinson combiner would be 3 dB.
    """

    ports = {"out": OUT}
    defaults = {"loss": 0.0}

    def pin_role(self, pin_name):
        if self.canonical(pin_name).startswith("in"):
            return IN
        return super().pin_role(pin_name)

    def nf_db(self, f):
        return self.num("loss")

    def process(self, inputs):
        g = db_to_voltage_ratio(-self.num("loss"))
        sigs = list(inputs.values())
        out = sigs[0].empty_like()
        for sig in sigs:
            out.merge(sig, g)
        return {"out": out}
