from __future__ import annotations

import numpy as np

from ..signal import add_input_noise
from ..units import db_to_voltage_ratio
from .base import IN, LO, OUT, Block, register
from .rf import cubic_compression


@register("mixer")
class Mixer(Block):
    """Behavioral switching mixer.

    The strongest LO component is hard-limited to a unit phasor, so each RF
    carrier produces sum and difference products at the conversion gain.
    LO-IF and RF-IF leakage are added at the IF port. The RF input sees the
    mixer's NF and IIP3. LO-RF isolation needs reverse signal flow and is not
    modeled yet.
    """

    ports = {"RF": IN, "LO": LO, "IF": OUT}
    defaults = {"gain": 0.0, "nf": 0.0, "plo": 7.0, "iip3": float("inf"),
                "lo_rf": float("inf"), "lo_if": float("inf"), "rf_if": float("inf")}

    def nf_db(self, f):
        return self.num("nf")

    def iip3_dbm(self):
        return self.num("iip3")

    def process(self, inputs):
        rf = add_input_noise(inputs["RF"], self.num("nf"), self.settings.noise_rng())
        lo = inputs.get("LO")
        out = rf.empty_like()
        if lo is None or not lo.comps:
            self.warn("no LO signal; output has leakage only")
        else:
            f_lo = lo.strongest()
            p_lo = lo.power_dbm(f_lo)
            if p_lo < self.num("plo") - 3:
                self.warn(f"LO drive {p_lo:.1f} dBm is more than 3 dB below plo={self.num('plo'):g} dBm")
            b = lo.comps[f_lo]
            u = b / np.maximum(np.abs(b), 1e-30)
            g = db_to_voltage_ratio(self.num("gain"))
            for f_rf, a in rf.comps.items():
                a = cubic_compression(a, self.iip3_dbm(), rf.z0)
                out.add(f_rf + f_lo, g * a * u)
                d = f_rf - f_lo
                if d >= 0:
                    out.add(d, g * a * np.conj(u))
                else:
                    out.add(-d, g * np.conj(a) * u)
            out.merge(lo, db_to_voltage_ratio(-self.num("lo_if")))
        out.merge(inputs["RF"], db_to_voltage_ratio(-self.num("rf_if")))
        return {"IF": out}
