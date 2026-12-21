"""Parameter sweeps, such as BER against Eb/N0."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .digital import ber_theory
from .engine import Result, run_netlist
from .netlist import Netlist, load
from .units import parse_value


def parse_values(text: str) -> list[float]:
    """``"0:2:10"`` (start:step:stop, inclusive) or ``"0,3,6"``."""
    text = text.strip()
    if ":" in text:
        start, step, stop = (parse_value(v) for v in text.split(":"))
        n = int(np.floor((stop - start) / step + 1e-9)) + 1
        return [start + i * step for i in range(n)]
    return [parse_value(v) for v in text.split(",") if v.strip()]


def sweep(netlist: Netlist | str | Path, target: str, values, **settings):
    """Run once per value of ``target`` (``"REFDES.param"``). Yields (value, Result)."""
    if not isinstance(netlist, Netlist):
        settings.setdefault("base_dir", str(Path(netlist).resolve().parent))
        netlist = load(netlist)
    ref, _, prop = target.partition(".")
    if not prop:
        raise ValueError("target must look like REFDES.param, e.g. X1.ebn0")
    netlist.element(ref)  # fail early on a bad refdes
    for v in values:
        nl = copy.deepcopy(netlist)
        nl.element(ref).props[prop] = f"{v:g}"
        yield v, run_netlist(nl, **settings)


@dataclass
class BerPoint:
    value: float
    ber: float
    errors: int
    bits: int
    theory: float | None


def ber_curve(netlist, target: str, values, demod: str | None = None, **settings) -> tuple[str, list[BerPoint]]:
    points = []
    scheme = ""
    for v, res in sweep(netlist, target, values, **settings):
        m = _pick(res, demod)
        scheme = m.scheme
        th = ber_theory(m.scheme, v) if target.lower().endswith(".ebn0") else None
        points.append(BerPoint(v, m.ber, m.errors, m.bits, None if th is None else float(th)))
    return scheme, points


def _pick(res: Result, demod: str | None):
    if not res.measurements:
        raise ValueError("the diagram has no dig_demod block to measure BER with")
    if demod:
        return res.measurements[demod]
    return next(iter(res.measurements.values()))


def format_ber(target: str, points: list[BerPoint]) -> str:
    lines = [f"{target:>12s}  {'BER':>10s}  {'errors':>7s}  {'bits':>8s}  {'theory':>10s}"]
    for p in points:
        th = f"{p.theory:10.3e}" if p.theory is not None else f"{'-':>10s}"
        lines.append(f"{p.value:12g}  {p.ber:10.3e}  {p.errors:7d}  {p.bits:8d}  {th}")
    return "\n".join(lines)


def plot_ber(target: str, scheme: str, points: list[BerPoint], path: str | None = None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.array([p.value for p in points])
    ber = np.array([p.ber for p in points])
    seen = ber > 0
    ax.semilogy(x[seen], ber[seen], "o-", label=f"simulated ({scheme})")
    for p in points:
        if p.ber == 0:
            ax.annotate("0 errors", (p.value, 1.0 / max(p.bits, 1)), fontsize=7, ha="center")
    if any(p.theory is not None for p in points):
        xf = np.linspace(x.min(), x.max(), 200)
        ax.semilogy(xf, ber_theory(scheme, xf), "--", label="theory (AWGN)")
    ax.set_xlabel("Eb/N0 (dB)" if target.lower().endswith(".ebn0") else target)
    ax.set_ylabel("bit error rate")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title(f"BER sweep of {target}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
