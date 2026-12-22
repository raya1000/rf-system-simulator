"""Reader for Touchstone S-parameter files (``.s1p`` ... ``.sNp``, version 1 and 2.0).

Handles MA, DB and RI data, any frequency unit, matrices wrapped over several
lines, the version 1 two-port order (S11 S21 S12 S22), and the noise
parameters that may follow two-port data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_UNIT = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


@dataclass
class Noise:
    """Two-port noise parameters: Fmin (dB), optimum source reflection, Rn / R."""

    f: np.ndarray
    fmin_db: np.ndarray
    gamma_opt: np.ndarray
    rn: np.ndarray

    def nf_db(self, f_hz) -> np.ndarray:
        """Noise figure with a matched source (reflection 0), held flat outside the data."""
        fmin = 10 ** (np.interp(f_hz, self.f, self.fmin_db) / 10)
        gopt = np.interp(f_hz, self.f, self.gamma_opt.real) + 1j * np.interp(f_hz, self.f, self.gamma_opt.imag)
        rn = np.interp(f_hz, self.f, self.rn)
        return 10 * np.log10(fmin + 4 * rn * np.abs(gopt) ** 2 / np.abs(1 + gopt) ** 2)


@dataclass
class Touchstone:
    f: np.ndarray  # Hz, increasing
    s: np.ndarray  # [frequency, output port, input port]
    z0: float
    noise: Noise | None = None

    @property
    def ports(self) -> int:
        return self.s.shape[1]

    def renormalized(self, z0: float) -> np.ndarray:
        """S-parameters referred to ``z0`` instead of the file's reference resistance."""
        if abs(z0 - self.z0) < 1e-9:
            return self.s
        rho = (z0 - self.z0) / (z0 + self.z0)
        eye = np.eye(self.ports)
        return (self.s - rho * eye) @ np.linalg.inv(eye - rho * self.s)


def _complex(a: np.ndarray, b: np.ndarray, fmt: str) -> np.ndarray:
    if fmt == "RI":
        return a + 1j * b
    mag = 10 ** (a / 20) if fmt == "DB" else a
    return mag * np.exp(1j * np.deg2rad(b))


def read_touchstone(path: str | Path) -> Touchstone:
    path = Path(path)
    m = re.search(r"\.s(\d+)p$", path.name, re.IGNORECASE)
    n = int(m.group(1)) if m else 0
    unit, fmt, z0 = 1e9, "MA", 50.0  # the format's defaults
    order_21_12 = True  # version 1 two-port order
    n_freq = None
    seen_options = False
    section = "network"
    net: list[list[float]] = []  # numbers per line, comments stripped
    noise: list[list[float]] = []
    want_reference = False
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if seen_options:  # only the first option line counts
                continue
            seen_options = True
            toks = line[1:].upper().split()
            i = 0
            while i < len(toks):
                t = toks[i]
                if t in _UNIT:
                    unit = _UNIT[t]
                elif t in ("MA", "DB", "RI"):
                    fmt = t
                elif t == "R" and i + 1 < len(toks):
                    z0 = float(toks[i + 1])
                    i += 1
                elif t in ("Y", "Z", "G", "H"):
                    raise ValueError(f"{path.name}: holds {t}-parameters; only S-parameters are supported")
                i += 1
            continue
        if line.startswith("["):
            key, _, rest = line[1:].partition("]")
            key, rest = key.strip().lower(), rest.strip()
            want_reference = False
            if key == "number of ports":
                n = int(rest)
            elif key == "number of frequencies":
                n_freq = int(rest)
            elif key == "two-port data order":
                order_21_12 = rest.startswith("21")
            elif key == "matrix format" and rest.lower() != "full":
                raise ValueError(f"{path.name}: matrix format {rest!r} is not supported, only Full")
            elif key == "mixed-mode order":
                raise ValueError(f"{path.name}: mixed-mode data are not supported")
            elif key == "reference":
                refs = [float(x) for x in rest.split()]
                want_reference = not refs
                z0 = _one_reference(refs, z0, path)
            elif key == "network data":
                section = "network"
            elif key == "noise data":
                section = "noise"
            elif key == "end":
                break
            continue
        vals = [float(x) for x in line.split()]
        if want_reference:
            z0 = _one_reference(vals, z0, path)
            want_reference = False
            continue
        (net if section == "network" else noise).append(vals)
    if not n:
        raise ValueError(f"{path.name}: cannot tell the number of ports; name the file .s1p, .s2p, ...")

    width = 1 + 2 * n * n
    if n == 2 and not noise:  # version 1: noise rows (5 numbers) start where frequency steps back
        for k, row in enumerate(net):
            if len(row) == 5 and k and row[0] <= net[k - 1][0]:
                net, noise = net[:k], net[k:]
                break
    flat = np.array([x for row in net for x in row])
    if flat.size == 0 or flat.size % width:
        raise ValueError(f"{path.name}: {flat.size} numbers do not form rows of {width} for {n} ports")
    data = flat.reshape(-1, width)
    if n_freq is not None and len(data) != n_freq:
        raise ValueError(f"{path.name}: expected {n_freq} frequencies, found {len(data)}")
    f = data[:, 0] * unit
    if np.any(np.diff(f) <= 0):
        raise ValueError(f"{path.name}: frequencies must increase")
    s = _complex(data[:, 1::2], data[:, 2::2], fmt).reshape(-1, n, n)
    if n == 2 and order_21_12:
        s = s.transpose(0, 2, 1)
    nz = None
    if noise:
        d = np.array([x for row in noise for x in row]).reshape(-1, 5)
        nz = Noise(d[:, 0] * unit, d[:, 1], d[:, 2] * np.exp(1j * np.deg2rad(d[:, 3])), d[:, 4])
    return Touchstone(f, s, z0, nz)


def _one_reference(refs: list[float], z0: float, path: Path) -> float:
    if not refs:
        return z0
    if max(refs) - min(refs) > 1e-9:
        raise ValueError(f"{path.name}: ports with different reference impedances are not supported")
    return refs[0]
