from __future__ import annotations

import numpy as np

from ..signal import Signal, add_input_noise
from ..units import db_to_voltage_ratio, dbm_to_vpeak
from .base import IN, OUT, REF, Block, register


def cubic_compression(x: np.ndarray, iip3_dbm: float, z0: float) -> np.ndarray:
    """First-zone envelope of a memoryless cubic, y = x (1 - |x|^2 / A_ip3^2).

    A_ip3 is the input IP3 amplitude. The curve is held at its peak beyond
    |x| = A_ip3 / sqrt(3), so the output saturates instead of folding back.
    """
    if not np.isfinite(iip3_dbm):
        return x
    a2 = dbm_to_vpeak(iip3_dbm, z0) ** 2
    mag = np.abs(x)
    x_sat = np.sqrt(a2 / 3.0)
    y_sat = x_sat * (2.0 / 3.0)
    y = x * (1.0 - mag**2 / a2)
    over = mag > x_sat
    if np.any(over):
        y[over] = x[over] / mag[over] * y_sat
    return y


@register("attenuator")
class Attenuator(Block):
    ports = {"1": IN, "2": OUT, "gnd": REF}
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
    """Gain, NF and compression from OIP3. Compression is applied per carrier
    (intermodulation between separate carriers is a later addition)."""

    ports = {"in": IN, "out": OUT}
    defaults = {"gain": 0.0, "nf": 0.0, "oip3": float("inf")}

    def iip3_dbm(self):
        return self.num("oip3") - self.num("gain")

    def nf_db(self, f):
        return self.num("nf")

    def process(self, inputs):
        sig = add_input_noise(inputs["in"], self.num("nf"), self.settings.noise_rng())
        g = db_to_voltage_ratio(self.num("gain"))
        out = sig.empty_like()
        for fc, x in sig.comps.items():
            out.add(fc, g * cubic_compression(x, self.iip3_dbm(), sig.z0))
        return {"out": out}
