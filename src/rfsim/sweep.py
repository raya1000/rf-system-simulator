"""Parameter sweeps: rerun a diagram over one or two parameters and tabulate results.

``run_sweep("rx.json", {"AT1.db": [0, 10, 20]}, ["power(N006)", "nf"])`` returns a
:class:`SweepResult` with one row per point. Any parameter of any block can be
swept, and any of these can be measured:

=====================  ====================================================
``power(NET)``         power of the strongest carrier on NET, dBm
``power(NET, F)``      power of the single spectral line at F, dBm
``freq(NET)``          frequency of the strongest carrier on NET, Hz
``gain`` ``nf``        cascade gain and noise figure from the RF budget, dB
``iip3`` ``oip3``      cascade intercept points from the RF budget, dBm
``snr``                budget SNR in 1 Hz, dB
``ber`` ``evm``        digital receiver results (%, dB and Hz for evm, mer
``mer`` ``offset``     and offset)
``lock``               PLL lock time, s (nan if it did not lock)
``phase_error``        PLL phase error once locked, degrees rms
``pull``               VCO offset from its nominal frequency, Hz
``agc_gain``           mean AGC gain after ``settle``, dB
=====================  ====================================================

Powers are averages over the record after ``settle`` and include the noise in the
envelope bandwidth. ``power(NET)`` follows whichever carrier is strongest, so give
the frequency when leakage could overtake the wanted signal during a sweep.
Budget measures take an optional output net, ``nf(N004)``, and digital ones an
optional receiver, ``ber(U2)``; ``ber`` also takes a data decoder. The loop measures take
an optional block, ``lock(U3)``.

A diagram can carry its own sweep in the directives field::

    .sweep AT1.db=0:10:40 measure=power(N006),nf
"""

from __future__ import annotations

import copy
import csv
import math
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .digital import ber_theory
from .engine import Result, run_netlist
from .hierarchy import flatten
from .netlist import Netlist, load
from .signal import Signal
from .units import parse_value

MAX_POINTS = 10_000

BUDGET = {"gain": "cum_gain_db", "nf": "cum_nf_db", "iip3": "cum_iip3_dbm", "snr": "snr_db_hz"}
DIGITAL = {"ber": "ber", "evm": "evm_pct", "mer": "mer_db", "offset": "freq_offset_hz"}
LOOPS = ("lock", "phase_error", "pull", "agc_gain")
UNITS = {"power": "dBm", "freq": "Hz", "gain": "dB", "nf": "dB", "iip3": "dBm", "oip3": "dBm", "snr": "dB in 1 Hz",
         "ber": "", "evm": "%", "mer": "dB", "offset": "Hz",
         "lock": "s", "phase_error": "deg", "pull": "Hz", "agc_gain": "dB"}

# a number with a scale suffix and unit; "16qam" and "8psk" are names, not numbers
_NUMERIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*(T|G|Meg|MEG|meg|M|K|k|m|u|µ|n|p|f)?"
                      r"(Hz|dBm|dB|V|s|W|Ohm|deg|rad)?$")


# ---------------------------------------------------------------- parsing
def parse_values(text: str) -> list[float | str]:
    """``"0:2:10"`` (start:step:stop, inclusive) or ``"0,3,6"``. List entries that
    are not numbers are kept as text: ``"Butterworth,Chebyshev"``."""
    text = text.strip()
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 3:
            raise ValueError(f"{text!r}: a range is start:step:stop")
        start, step, stop = (parse_value(v) for v in parts)
        if step == 0 or (stop - start) / step < 0:
            raise ValueError(f"{text!r}: the step does not lead from {parts[0]} to {parts[2]}")
        n = int(np.floor((stop - start) / step + 1e-9)) + 1
        if n > MAX_POINTS:
            raise ValueError(f"{text!r}: {n} points is more than {MAX_POINTS}")
        return [start + i * step for i in range(n)]
    vals = [v.strip() for v in text.split(",") if v.strip()]
    if not vals:
        raise ValueError("no sweep values given")
    return [parse_value(v) if _NUMERIC.match(v) else v for v in vals]


def split_target(target: str) -> tuple[str, str]:
    """``"U1.A1.gain"`` -> ``("U1.A1", "gain")``: the parameter follows the last dot."""
    ref, _, prop = target.strip().rpartition(".")
    if not ref or not prop:
        raise ValueError("target must look like REFDES.param, e.g. X1.ebn0")
    return ref, prop


def parse_measures(text: str) -> list[str]:
    """Split ``"power(N1, 10M), nf"`` at the commas outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [m.strip() for m in out if m.strip()]


def _parse_measure(text: str) -> tuple[str, list[str]]:
    m = re.match(r"^\s*(\w+)\s*(?:\((.*)\))?\s*$", text)
    if not m or m.group(1).lower() not in UNITS:
        raise ValueError(f"unknown measurement {text!r}; use one of {', '.join(UNITS)}")
    args = [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]
    name = m.group(1).lower()
    if name in ("power", "freq") and not args:
        raise ValueError(f"{name} needs a net, for example {name}(N001)")
    if len(args) > (2 if name == "power" else 1):
        raise ValueError(f"{text!r} has too many arguments")
    return name, args


def measure(result: Result, text: str) -> float:
    """Evaluate one measurement on a finished run."""
    name, args = _parse_measure(text)
    if name in ("power", "freq"):
        if args[0] not in result.nets:
            raise ValueError(f"{text}: no net named {args[0]!r}")
        if len(args) == 2:
            return result.tone_dbm(args[0], parse_value(args[1]))
        sig = result.nets[args[0]]
        skip = min(int(round(result.settings.settle * sig.fs)), sig.n - 1)  # leave out filters settling
        rows = Signal(sig.fs, sig.n - skip, sig.z0, 0.0, {fc: x[skip:] for fc, x in sig.comps.items()}).table()
        if not rows:
            return -math.inf if name == "power" else math.nan
        return rows[0][1] if name == "power" else rows[0][0]
    if name == "ber":  # a data decoder counts errors too; a digital receiver goes first
        decoders = [r for r, st in result.loops.items() if "ber" in st.values]
        ref = args[0] if args else None if result.measurements else next(iter(decoders), None)
        if ref in decoders:
            return result.loops[ref].values["ber"]
    if name in DIGITAL:
        return float(getattr(_pick(result, args[0] if args else None), DIGITAL[name]))
    if name in LOOPS:
        found = {r: st for r, st in result.loops.items() if name in st.values}
        ref = args[0] if args else next(iter(found), None)
        if ref not in found:
            raise ValueError(f"{text}: the diagram has no {'AGC' if name == 'agc_gain' else 'PLL'}"
                             + (f" named {ref}" if ref else ""))
        return found[ref].values[name]
    from .budget import cascade

    if result.settings.mode != "envelope":
        raise ValueError(f"{name} comes from the RF budget, which needs envelope mode")
    if args and args[0] not in result.graph.driver:
        raise ValueError(f"{text}: no driven net named {args[0]!r}")
    stages = cascade(result, args[0] if args else None)
    if not stages:
        return math.nan
    last = stages[-1]
    if name == "oip3":
        return last.cum_iip3_dbm + last.cum_gain_db
    return float(getattr(last, BUDGET[name]))


def default_measures(result: Result) -> list[str]:
    """BER and EVM with a digital receiver, otherwise output power, gain and NF."""
    if result.measurements:
        return ["ber", "evm"]
    if any("ber" in st.values for st in result.loops.values()):
        return ["ber"]
    outs = result.graph.output_nets()
    out = [f"power({outs[-1]})"] if outs else []
    return out + (["gain", "nf"] if result.settings.mode == "envelope" else [])


def parse_sweep_directive(text: str) -> tuple[dict[str, list], list[str]]:
    """Read the ``.sweep`` line: ``({target: values}, [measures])``, both empty if absent."""
    params: dict[str, list] = {}
    measures: list[str] = []
    for line in (text or "").splitlines():
        if not line.strip().lower().startswith(".sweep"):
            continue
        # let "measure=power(N1, 10M), nf" contain blanks
        body, _, meas = line.strip()[6:].partition("measure=")
        measures += parse_measures(meas.strip().strip("'\""))
        for tok in shlex.split(body):
            target, eq, vals = tok.partition("=")
            if not eq:
                raise ValueError(f".sweep: expected REF.param=VALUES, got {tok!r}")
            params[target] = parse_values(vals)
    return params, measures


# ---------------------------------------------------------------- running
def _load(netlist, settings: dict) -> Netlist:
    if not isinstance(netlist, Netlist):
        settings.setdefault("base_dir", str(Path(netlist).resolve().parent))
        netlist = load(netlist)
    return flatten(netlist, settings.get("base_dir", ""))


def _text(v) -> str:
    return v if isinstance(v, str) else f"{v:.12g}"


def _with(netlist: Netlist, point: dict) -> Netlist:
    nl = copy.deepcopy(netlist)
    for target, v in point.items():
        ref, prop = split_target(target)
        nl.element(ref).props[prop] = _text(v)
    return nl


def _check_target(netlist: Netlist, target: str) -> None:
    ref, _ = split_target(target)
    if ref not in {e.refdes for e in netlist.elements}:
        raise KeyError(f"{target}: the diagram has no block {ref!r}")


def sweep(netlist: Netlist | str | Path, target: str, values, **settings):
    """Run once per value of ``target`` (``"REFDES.param"``). Yields (value, Result)."""
    netlist = _load(netlist, settings)
    _check_target(netlist, target)  # fail early on a bad refdes
    for v in values:
        yield v, run_netlist(_with(netlist, {target: v}), **settings)


@dataclass
class SweepResult:
    """``data[i, k]`` is measurement ``k`` at ``points[i]`` (one value per target)."""

    targets: list[str]
    values: list[list]
    measures: list[str]
    points: list[tuple]
    data: np.ndarray
    warnings: list[str] = field(default_factory=list)
    title: str = ""

    def column(self, name: str) -> np.ndarray:
        return self.data[:, self.measures.index(name)]

    def curves(self, name: str) -> list[tuple[str, list, np.ndarray]]:
        """One (label, x values, y) per value of the second parameter."""
        y = self.column(name)
        if len(self.targets) == 1:
            return [("", self.values[0], y)]
        n = len(self.values[0])
        return [(f"{self.targets[1]} = {_pretty(v)}", self.values[0][: len(y[j * n: (j + 1) * n])],
                 y[j * n: (j + 1) * n])
                for j, v in enumerate(self.values[1]) if j * n < len(y)]


def run_sweep(netlist: Netlist | str | Path, params: dict[str, list] | None = None,
              measures: list[str] | None = None, progress=None, **settings) -> SweepResult:
    """Sweep one or two parameters and record ``measures`` at every point.

    Without ``params`` or ``measures`` the diagram's ``.sweep`` line is used.
    The first parameter varies fastest and is the x axis of the plot.
    ``progress(done, total)`` is called after each point; returning False stops
    the sweep and keeps the points finished so far.
    """
    netlist = _load(netlist, settings)
    d_params, d_measures = parse_sweep_directive(netlist.directives)
    params = dict(params or d_params)
    measures = list(measures or d_measures)
    if not 1 <= len(params) <= 2:
        raise ValueError("give one or two parameters to sweep, as REF.param=VALUES or a .sweep line in the diagram")
    for t in params:
        _check_target(netlist, t)
    for m in measures:
        _parse_measure(m)
    targets, values = list(params), [list(v) for v in params.values()]
    second = values[1] if len(values) > 1 else [None]
    points = [(a,) if b is None else (a, b) for b in second for a in values[0]]
    if len(points) > MAX_POINTS:
        raise ValueError(f"{len(points)} points is more than {MAX_POINTS}")
    rows, warnings = [], []
    for i, pt in enumerate(points):
        res = run_netlist(_with(netlist, dict(zip(targets, pt))), **settings)
        if i == 0:
            measures = measures or default_measures(res)
            for t in targets:
                ref, prop = split_target(t)
                if ref in res.graph.blocks and prop not in res.graph.blocks[ref].params_read:
                    warnings.append(f"{ref} did not use a parameter named {prop!r}, so sweeping it has no effect")
        rows.append([measure(res, m) for m in measures])
        warnings += [w for w in res.warnings if w not in warnings]
        if progress is not None and progress(i + 1, len(points)) is False:
            break
    return SweepResult(targets, values, measures, points[: len(rows)], np.array(rows, dtype=float), warnings,
                       netlist.title)


# ---------------------------------------------------------------- output
def _pretty(v) -> str:
    if isinstance(v, str):
        return v
    for s, u in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= s:
            return f"{v / s:.9g}{u}"
    return f"{v:.6g}"


def _fmt(name: str, v: float) -> str:
    if name.startswith("ber"):
        return f"{v:.3e}"
    return f"{v:.6g}" if name.startswith(("freq", "offset", "lock", "pull", "phase_error")) else f"{v:.2f}"


def header(name: str) -> str:
    unit = UNITS[_parse_measure(name)[0]]
    return f"{name} [{unit}]" if unit else name


def format_sweep(res: SweepResult) -> str:
    head = res.targets + [header(m) for m in res.measures]
    rows = [[_pretty(v) for v in pt] + [_fmt(m, y) for m, y in zip(res.measures, row)]
            for pt, row in zip(res.points, res.data)]
    w = [max(len(r[c]) for r in [head] + rows) for c in range(len(head))]
    lines = ["  ".join(x.rjust(w[c]) for c, x in enumerate(r)) for r in [head] + rows]
    return "\n".join(lines + [f"warning: {m}" for m in res.warnings])


def write_csv(res: SweepResult, path: str | Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(res.targets + [header(m) for m in res.measures])
        for pt, row in zip(res.points, res.data):
            w.writerow([_text(v) for v in pt] + [f"{y:.10g}" for y in row])
    return Path(path)


def axis_scale(values) -> tuple[float, str]:
    """Divide-by and prefix that suit a numeric axis, e.g. (1e6, "M")."""
    top = max((abs(v) for v in values), default=0.0)
    for s, u in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if top >= s:
            return s, u
    return 1.0, ""


def plot_sweep(res: SweepResult, path: str | None = None):
    """One panel per measurement; the second parameter gives a family of curves."""
    import matplotlib.pyplot as plt

    k = len(res.measures)
    fig, axes = plt.subplots(k, 1, figsize=(8, 1.2 + 2.6 * k), sharex=True, squeeze=False)
    numeric = all(not isinstance(v, str) for v in res.values[0])
    s, u = axis_scale(res.values[0]) if numeric else (1.0, "")
    many = len(res.targets) > 1 and len(res.values[1]) > 1
    colours = plt.cm.viridis(np.linspace(0, 0.85, len(res.values[1]))) if many else ["C0"]
    for ax, m in zip(axes[:, 0], res.measures):
        log = m.startswith("ber")
        for (label, x, y), c in zip(res.curves(m), colours):
            xs = np.array(x) / s if numeric else np.arange(len(x))
            ok = np.isfinite(y) & ((y > 0) | (not log))
            ax.plot(xs[ok], y[ok], "o-", ms=3.5, lw=1.4, color=c, label=label or None)
        if log and np.any(res.column(m) > 0):
            ax.set_yscale("log")
        if not numeric:
            ax.set_xticks(range(len(res.values[0])), res.values[0])
        ax.set_ylabel(header(m).replace(" [", "\n["))
        ax.grid(True, which="both", alpha=0.3)
    if len(res.targets) > 1:
        axes[0, 0].legend(fontsize=8, ncols=1 + len(res.values[1]) // 5)
    axes[-1, 0].set_xlabel(res.targets[0] + (f" ({u})" if u else ""))
    fig.suptitle(f"{res.title}: sweep of {' and '.join(res.targets)}" if res.title
                 else f"Sweep of {' and '.join(res.targets)}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


# ---------------------------------------------------------------- BER against theory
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
        if demod not in res.measurements:
            raise ValueError(f"no dig_demod named {demod!r}; the diagram has {', '.join(res.measurements)}")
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
