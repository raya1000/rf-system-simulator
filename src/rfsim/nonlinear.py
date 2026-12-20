"""Memoryless polynomial nonlinearity across all carriers on a net.

The net voltage v(t) = Re{sum x_k e^(j w_k t)} is written as a sum of signed
tones z = x/2 at +f_k and conj(x)/2 at -f_k. Each polynomial term a_n v^n is
expanded over every combination of n tones, so harmonics, intermodulation
between widely spaced carriers (fi +/- fj, 2fi - fj, ...) and in-band
compression all come from one rule. Products above ``fmax`` or below the
power floor are dropped.

Coefficients from datasheet numbers (A = intercept amplitude in volts peak):

    a3 = -(4/3) a1 / A_ip3^2     a2 = a1 / A_ip2

Inputs are clamped so the sum of carrier amplitudes never exceeds
A_ip3 / sqrt(3), the point where a single-tone cubic peaks. Beyond it the
output holds at saturation instead of folding back.
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np

from .signal import FREQ_RESOLUTION, Signal
from .units import dbm_to_vpeak, dbm_to_watts


def coefficients(gain_v: float, iip3_dbm: float = math.inf, iip2_dbm: float = math.inf,
                 z0: float = 50.0) -> dict[int, float]:
    coeffs = {1: gain_v}
    if math.isfinite(iip2_dbm):
        coeffs[2] = gain_v / dbm_to_vpeak(iip2_dbm, z0)
    if math.isfinite(iip3_dbm):
        coeffs[3] = -(4.0 / 3.0) * gain_v / dbm_to_vpeak(iip3_dbm, z0) ** 2
    return coeffs


def _multiplicity(combo: tuple[int, ...]) -> int:
    m = math.factorial(len(combo))
    for c in Counter(combo).values():
        m //= math.factorial(c)
    return m


def polynomial(sig: Signal, coeffs: dict[int, float], fmax: float = math.inf,
               floor_dbm: float = -200.0, x_sat: float | None = None) -> Signal:
    out = sig.empty_like()
    if not sig.comps:
        return out
    keys = list(sig.comps)
    xs = [sig.comps[k] for k in keys]
    if x_sat is not None and len(coeffs) > 1:
        total = np.sum([np.abs(x) for x in xs], axis=0)
        scale = np.where(total > x_sat, x_sat / np.maximum(total, 1e-300), 1.0)
        xs = [x * scale for x in xs]

    # linear term keeps the carrier keys exactly
    a1 = coeffs.get(1, 0.0)
    if a1:
        for k, x in zip(keys, xs):
            out.add(k, a1 * x)

    tones = []
    for k, x in zip(keys, xs):
        tones.append((k, x / 2))
        tones.append((-k, np.conj(x) / 2))
    floor_w = dbm_to_watts(floor_dbm)

    for order, a in coeffs.items():
        if order < 2 or a == 0:
            continue
        acc: dict[float, np.ndarray] = {}
        for combo in combinations_with_replacement(range(len(tones)), order):
            f = sum(tones[i][0] for i in combo)
            f = round(f / FREQ_RESOLUTION) * FREQ_RESOLUTION
            if f < 0 or f > fmax:
                continue
            prod = tones[combo[0]][1]
            for i in combo[1:]:
                prod = prod * tones[i][1]
            term = (a * _multiplicity(combo)) * prod
            acc[f] = acc[f] + term if f in acc else term
        for f, c in acc.items():
            x = c if f == 0 else 2 * c  # C_0 is the real DC part; C_F + C_-F = 2 Re{C_F ...}
            p = np.mean(np.abs(x) ** 2) / (2 * sig.z0)
            if p >= floor_w:
                out.add(f, x)
    return out
