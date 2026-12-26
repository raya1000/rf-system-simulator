"""Engineering-number parsing and RF unit conversions.

Suffix rules for the simulator (decided for this project):
``M`` and ``Meg`` both mean mega (1e6); lowercase ``m`` means milli.
Trailing unit letters such as ``Hz`` or ``dB`` are ignored.
"""

from __future__ import annotations

import math
import re

K_BOLTZMANN = 1.380649e-23
T0 = 290.0
KT0 = K_BOLTZMANN * T0  # W/Hz, about -174 dBm/Hz

_NUMBER = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµ]*)\s*$")

_SUFFIX = {
    "T": 1e12,
    "G": 1e9,
    "M": 1e6,
    "K": 1e3,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}


def parse_value(text: str | float | int) -> float:
    """Parse ``"100M"``, ``"100Meg"``, ``"1.5G"``, ``"10k"``, ``"-6"`` into a float."""
    if isinstance(text, (int, float)):
        return float(text)
    match = _NUMBER.match(str(text))
    if not match:
        raise ValueError(f"cannot parse number {text!r}")
    number, suffix = match.groups()
    value = float(number)
    if not suffix:
        return value
    if suffix.lower().startswith("meg"):
        return value * 1e6
    return value * _SUFFIX.get(suffix[0], 1.0)


def format_value(v: float) -> str:
    """Short text that :func:`parse_value` reads back: ``100k``, ``10.7Meg``, ``200m``."""
    v = float(f"{v:.6g}")  # round first, so 999999.99 becomes 1Meg and not 1000k
    for scale, suffix in ((1e9, "G"), (1e6, "Meg"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n")):
        if abs(v) >= scale:
            return f"{v / scale:.6g}{suffix}"
    return f"{v:g}"


def dbm_to_watts(p_dbm: float) -> float:
    return 10.0 ** ((p_dbm - 30.0) / 10.0)


def watts_to_dbm(p_w: float) -> float:
    return 10.0 * math.log10(p_w) + 30.0 if p_w > 0 else -math.inf


def dbm_to_vpeak(p_dbm: float, z0: float = 50.0) -> float:
    """Peak voltage of a sine delivering ``p_dbm`` into ``z0``."""
    return math.sqrt(2.0 * z0 * dbm_to_watts(p_dbm))


def vpeak_to_dbm(v_peak: float, z0: float = 50.0) -> float:
    return watts_to_dbm(v_peak**2 / (2.0 * z0))


def db_to_voltage_ratio(db: float) -> float:
    return 10.0 ** (db / 20.0)


def db_to_power_ratio(db: float) -> float:
    return 10.0 ** (db / 10.0)
