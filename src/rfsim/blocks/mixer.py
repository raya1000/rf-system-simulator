from __future__ import annotations

import math

import numpy as np

from ..nonlinear import coefficients, polynomial
from ..signal import add_input_noise
from ..units import db_to_voltage_ratio
from .base import IN, LO, OUT, Block, register
from .rf import saturation_amplitude


@register("mixer")
class Mixer(Block):
    """Behavioral switching mixer.

    The RF port sees the mixer's NF and a polynomial nonlinearity from IIP3
    (and IIP2 if given), so RF-side intermodulation and harmonics are mixed
    down too. The strongest LO carrier is hard-limited to a unit phasor. With
    ``lo_order`` > 1 its odd harmonics are used as a square wave would give
    them (n-th harmonic at 1/n), producing spurs at f_RF +/- n f_LO. LO-IF and
    RF-IF leakage are added at the IF port. LO-RF isolation needs reverse
    signal flow and is not modeled.
    """

    ports = {"RF": IN, "LO": LO, "IF": OUT}
    aliases = {"in": "RF", "rf": "RF", "lo": "LO", "out": "IF", "if": "IF"}
    defaults = {"gain": 0.0, "nf": 0.0, "plo": 7.0, "iip3": float("inf"), "iip2": float("inf"),
                "lo_rf": float("inf"), "lo_if": float("inf"), "rf_if": float("inf"), "lo_order": 1}

    def nf_db(self, f):
        return self.num("nf")

    def iip3_dbm(self):
        return self.num("iip3")

    def max_harmonic(self):
        return int(self.num("lo_order"))

    def process(self, inputs):
        s = self.settings
        fmax = s.fmax or math.inf
        rf_noisy = add_input_noise(inputs["RF"], self.num("nf"), s.noise_rng())
        z0 = rf_noisy.z0
        rf = polynomial(rf_noisy, coefficients(1.0, self.iip3_dbm(), self.num("iip2"), z0),
                        fmax, s.floor_dbm, saturation_amplitude(self.iip3_dbm(), z0))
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
            g = db_to_voltage_ratio(self.num("gain"))
            if f_lo == 0.0:
                # direct passband: the LO is a real waveform. Normalize it to a unit
                # cosine c = cos(theta) and use Chebyshev polynomials T_n(c) = cos(n theta)
                # for its odd harmonics, so the product stays band-limited.
                lo_real = b.real
                c = np.clip(lo_real / max(np.sqrt(2 * np.mean(lo_real**2)), 1e-30), -1.0, 1.0)
                drive = np.zeros_like(c)
                for h in range(1, int(self.num("lo_order")) + 1, 2):
                    coef = np.zeros(h + 1)
                    coef[h] = (-1) ** ((h - 1) // 2) / h
                    drive += np.polynomial.chebyshev.chebval(c, coef)
                for f_rf, a in rf.comps.items():
                    real_rf = a.real if f_rf == 0.0 else np.real(a * np.exp(2j * np.pi * f_rf * rf.t))
                    out.add(0.0, 2 * g * real_rf * drive)
                out.merge(lo, db_to_voltage_ratio(-self.num("lo_if")))
                out.merge(inputs["RF"], db_to_voltage_ratio(-self.num("rf_if")))
                return {"IF": out}
            u = b / np.maximum(np.abs(b), 1e-30)
            for h in range(1, int(self.num("lo_order")) + 1, 2):
                w = g * (-1) ** ((h - 1) // 2) / h
                uh = u**h
                f_h = h * f_lo
                for f_rf, a in rf.comps.items():
                    if f_rf + f_h <= fmax:
                        out.add(f_rf + f_h, w * a * uh)
                    d = f_rf - f_h
                    if d >= 0:
                        out.add(d, w * a * np.conj(uh))
                    else:
                        out.add(-d, w * np.conj(a) * uh)
            out.merge(lo, db_to_voltage_ratio(-self.num("lo_if")))
        out.merge(inputs["RF"], db_to_voltage_ratio(-self.num("rf_if")))
        return {"IF": out}
