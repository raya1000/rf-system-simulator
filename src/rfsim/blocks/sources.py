from __future__ import annotations

import numpy as np

from ..signal import Signal, thermal_noise
from ..units import KT0, dbm_to_vpeak, vpeak_to_dbm
from .base import OUT, REF, Block, register


@register("vsin")
class SineSource(Block):
    """CW sine source.

    ``power`` (dBm into z0) is the preferred level parameter. ``amplitude``
    (volts peak) is accepted for diagrams that do not yet carry ``power``.
    """

    ports = {"+": OUT, "-": REF}
    defaults = {"offset": 0.0, "phase": 0.0}

    def level_dbm(self) -> float:
        z0 = self.settings.z0
        if self.has("power"):
            return self.num("power")
        if self.has("amplitude"):
            return vpeak_to_dbm(self.num("amplitude"), z0)
        raise KeyError(f"{self.refdes}: needs 'power' (dBm) or 'amplitude' (V peak)")

    def frequencies(self) -> list[float]:
        return [self.num("freq")]

    def process(self, inputs):
        s = self.settings
        out = Signal(s.fs, self.n, s.z0, self.t0)
        f = self.num("freq")
        a = dbm_to_vpeak(self.level_dbm(), s.z0) * np.exp(1j * np.deg2rad(self.num("phase")))
        key = out.add(f, a)
        offset = self.num("offset")
        if offset:
            out.add(0.0, offset)
        rng = s.noise_rng()
        if rng is not None:
            # thermal noise of the source resistance, kT0 over the envelope bandwidth
            out.comps[key] = out.comps[key] + thermal_noise(self.n, KT0 * s.fs, s.z0, rng)
        return {"+": out}
