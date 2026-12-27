"""Turn a netlist into a block graph, order it, and run it."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field

import numpy as np

from .blocks import IN, LO, OUT, REGISTRY, Block, Settings
from .blocks.sparam import assign_ports
from .hierarchy import flatten
from .netlist import Netlist
from .signal import Signal
from .units import parse_value


@dataclass
class Graph:
    netlist: Netlist
    blocks: dict[str, Block]
    driver: dict[str, tuple[str, str]]  # net -> (refdes, pin)
    loads: dict[str, list[tuple[str, str]]]  # net -> [(refdes, pin)]
    order: list[str]
    warnings: list[str] = field(default_factory=list)

    def net_label(self, net: str) -> str:
        src = self.driver.get(net)
        dst = self.loads.get(net, [])
        left = f"{src[0]}.{src[1]}" if src else "?"
        right = ", ".join(f"{r}.{p}" for r, p in dst) or "output"
        return f"{net}: {left} -> {right}"

    def nets_in_order(self) -> list[str]:
        """Driven nets, in the order their drivers run."""
        out = []
        for ref in self.order:
            for net, (r, _) in self.driver.items():
                if r == ref and net not in out:
                    out.append(net)
        return out

    def output_nets(self) -> list[str]:
        """Driven nets that feed nothing. Control voltages come first, so the last one is
        the end of the signal path."""
        nets = [n for n in self.nets_in_order() if not self.loads.get(n)]
        return sorted(nets, key=lambda n: not self.is_aux(n))

    def is_aux(self, net: str) -> bool:
        ref, pin = self.driver[net]
        blk = self.blocks[ref]
        return blk.canonical(pin) in blk.aux_ports


def parse_directives(text: str) -> dict[str, str]:
    """Read ``.sim key=value ...`` lines from the netlist directives."""
    opts: dict[str, str] = {}
    for line in (text or "").splitlines():
        parts = shlex.split(line.strip())
        if parts and parts[0].lower() == ".sim":
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    opts[k.lower()] = v
    return opts


def settings_from(netlist: Netlist, **overrides) -> Settings:
    opts = parse_directives(netlist.directives)
    s = Settings()
    if "fs" in opts:
        s.fs = parse_value(opts["fs"])
        s.fs_given = True
    if "tstop" in opts:
        s.tstop = parse_value(opts["tstop"])
        s.tstop_given = True
    if "settle" in opts:
        s.settle = parse_value(opts["settle"])
    if "mode" in opts:
        s.mode = opts["mode"].lower()
    if "noise" in opts:
        s.noise = opts["noise"].lower() not in ("0", "off", "false", "no")
    if "seed" in opts:
        s.seed = int(parse_value(opts["seed"]))
    if "frame" in opts:
        s.frame = int(parse_value(opts["frame"]))
    if "fmax" in opts:
        s.fmax = parse_value(opts["fmax"])
    if "floor" in opts:
        s.floor_dbm = parse_value(opts["floor"])
    for k, v in overrides.items():
        if v is not None:
            setattr(s, k, v)
            if k in ("fs", "tstop"):
                setattr(s, f"{k}_given", True)
    if s.mode not in ("envelope", "passband"):
        raise ValueError(f"unknown mode {s.mode!r}; use envelope or passband")
    return s


def build(netlist: Netlist, settings: Settings) -> Graph:
    blocks: dict[str, Block] = {}
    driver: dict[str, tuple[str, str]] = {}
    loads: dict[str, list[tuple[str, str]]] = {}
    warnings: list[str] = []
    for el in netlist.elements:
        cls = REGISTRY.get(el.type)
        if cls is None:
            raise ValueError(f"{el.refdes}: no simulator block for type {el.type!r}")
        blocks[el.refdes] = cls(el, settings)
    assign_ports(blocks, netlist.ground)
    for el in netlist.elements:
        blk = blocks[el.refdes]
        for pin in el.pins:
            role = blk.pin_role(pin.name)
            unused = blk.canonical(pin.name) in blk.unused_inputs()
            if pin.net == netlist.ground:
                if role in (IN, LO, OUT) and not unused:
                    warnings.append(f"{el.refdes}.{pin.name} is tied to ground")
                continue
            if role == OUT:
                if pin.net in driver:
                    other = driver[pin.net]
                    raise ValueError(f"net {pin.net} has two drivers: {other[0]}.{other[1]} and {el.refdes}.{pin.name}")
                driver[pin.net] = (el.refdes, pin.name)
            elif role in (IN, LO):
                loads.setdefault(pin.net, []).append((el.refdes, pin.name))
    # users that need the signal; an input that is not in use may be open, or fed from further on
    needs = {net: [(r, p) for r, p in users if blocks[r].canonical(p) not in blocks[r].unused_inputs()]
             for net, users in loads.items()}
    for net, users in needs.items():
        if users and net not in driver:
            warnings.append(f"net {net} has no driver (used by {', '.join(r for r, _ in users)})")

    # Kahn topological sort on block dependencies
    deps = {ref: set() for ref in blocks}
    for net, users in needs.items():
        if net in driver:
            for ref, _ in users:
                deps[ref].add(driver[net][0])
    order: list[str] = []
    ready = sorted(r for r, d in deps.items() if not d)
    remaining = {r: set(d) for r, d in deps.items() if d}
    while ready:
        ref = ready.pop(0)
        order.append(ref)
        for r in sorted(remaining):
            remaining[r].discard(ref)
            if not remaining[r]:
                ready.append(r)
                del remaining[r]
    if remaining:
        raise ValueError(f"feedback loop between blocks: {', '.join(sorted(remaining))} (not supported yet)")
    return Graph(netlist, blocks, driver, loads, order, warnings)


@dataclass
class Result:
    graph: Graph
    settings: Settings
    nets: dict[str, Signal]
    warnings: list[str]
    notes: list[str] = field(default_factory=list)
    measurements: dict = field(default_factory=dict)  # refdes -> digital.Measurement
    loops: dict = field(default_factory=dict)  # refdes -> blocks.loops.LoopStatus

    def signal(self, net: str) -> Signal:
        return self.nets[net]

    def tone_dbm(self, net: str, f: float, start: float | None = None) -> float:
        """Power of a single spectral line at absolute frequency ``f`` (flat-top window).

        ``start`` skips the first part of the record, for example a filter's settling
        time; by default the ``settle`` setting is skipped.
        """
        from .plots import tone_power_dbm

        return tone_power_dbm(self.nets[net], f, self.settings.settle if start is None else start)

    def report(self, min_dbm: float = -200.0) -> str:
        lines = [f"{self.settings.mode.capitalize()} mode, fs = {self.settings.fs:g} Hz, {self.settings.n} samples, "
                 f"noise {'on' if self.settings.noise else 'off'}"]
        lines += self.notes
        for net in self.graph.nets_in_order():
            lines.append(self.graph.net_label(net))
            for fc, p in self.nets[net].table():
                if p >= min_dbm:
                    lines.append(f"    {fc / 1e6:12.6f} MHz  {p:8.2f} dBm")
        for m in self.measurements.values():
            lines.append(m.summary())
        for loop in self.loops.values():
            lines.append(loop.text)
        for w in self.warnings:
            lines.append(f"warning: {w}")
        return "\n".join(lines)


def plan(graph: Graph, settings: Settings) -> list[str]:
    """Frequency planner: choose the carrier span and check the sample rate.

    Without an explicit ``fmax`` the span covers every source frequency
    multiplied by the largest harmonic any block can create, summed along the
    longest chain of frequency-changing blocks, plus a margin of one envelope
    bandwidth. Products above it are dropped as they are created.
    """
    notes: list[str] = []
    src_f = []
    for blk in graph.blocks.values():
        if hasattr(blk, "frequencies"):
            src_f.extend(blk.frequencies())
    f_top = max(src_f, default=0.0)
    mult = 1
    for blk in graph.blocks.values():
        mult = max(mult, blk.max_harmonic())
    n_mixers = sum(1 for b in graph.blocks.values() if b.type_name == "mixer")
    f_span = f_top * (mult + n_mixers + 1)
    if settings.mode == "passband":
        auto_fs = float(f"{2.5 * max(f_span, 1.0):.2g}")
        if not settings.fs_given:
            settings.fs = auto_fs
        elif settings.fs < 2.2 * f_top:
            notes.append(f"planner: fs = {settings.fs:g} Hz cannot sample {f_top:g} Hz directly; "
                         f"raised to {auto_fs:g} Hz")
            settings.fs = auto_fs
        if not settings.tstop_given:
            settings.tstop = 10e-6
        elif settings.n > 5_000_000:
            notes.append(f"planner: tstop = {settings.tstop:g} s needs {settings.n} samples per net; "
                         "shortened to 10 us")
            settings.tstop = 10e-6
        notes.append(f"planner: direct passband mode, fs = {settings.fs / 1e6:g} MS/s, "
                     f"{settings.n} samples; content above {settings.fs / 2e6:g} MHz aliases")
    if not settings.fmax:
        settings.fmax = f_span + settings.fs
        if settings.mode == "envelope":
            notes.append(f"planner: carriers above {settings.fmax / 1e6:g} MHz are dropped")
    close = sorted(set(src_f))
    for a, b in zip(close, close[1:]):
        if 0 < b - a < 0.4 * settings.fs:
            notes.append(f"planner: sources at {a:g} Hz and {b:g} Hz share one envelope "
                         f"(closer than 0.4 fs = {0.4 * settings.fs:g} Hz)")
    if settings.frame and settings.frame < settings.n:
        notes.append(f"planner: {int(np.ceil(settings.n / settings.frame))} frames of {settings.frame} samples")
    return notes


@dataclass
class _Recorder:
    n: int
    fs: float
    z0: float
    comps: dict[float, np.ndarray] = field(default_factory=dict)

    def put(self, sig: Signal, start: int) -> None:
        for fc, x in sig.comps.items():
            if fc not in self.comps:
                self.comps[fc] = np.zeros(self.n, dtype=complex)
            self.comps[fc][start:start + sig.n] = x

    def signal(self) -> Signal:
        return Signal(self.fs, self.n, self.z0, 0.0, dict(self.comps))


def run_netlist(netlist: Netlist, **overrides) -> Result:
    settings = settings_from(netlist, **overrides)
    netlist = flatten(netlist, settings.base_dir)
    graph = build(netlist, settings)
    for blk in graph.blocks.values():
        if hasattr(blk, "link"):
            blk.link(graph)
    notes = netlist.notes + plan(graph, settings)
    n_total = settings.n
    frame = settings.frame if 0 < settings.frame < n_total else n_total
    rec = {net: _Recorder(n_total, settings.fs, settings.z0) for net in graph.driver}
    for start in range(0, n_total, frame):
        m = min(frame, n_total - start)
        t0 = start / settings.fs
        nets: dict[str, Signal] = {}
        empty = Signal(settings.fs, m, settings.z0, t0)
        for ref in graph.order:
            blk = graph.blocks[ref]
            blk.begin_frame(t0, m)
            inputs = {}
            for pin in blk.element.pins:
                if blk.pin_role(pin.name) in (IN, LO) and pin.net != graph.netlist.ground:
                    inputs[blk.canonical(pin.name)] = nets.get(pin.net, empty)
            for pin_name, sig in blk.process(inputs).items():
                net = blk.pin_net(pin_name)
                nets[net] = sig
                rec[net].put(sig, start)
    if frame < n_total:
        for ref in graph.order:
            blk = graph.blocks[ref]
            for pin_name, sig in (blk.finish() if hasattr(blk, "finish") else {}).items():
                net = blk.pin_net(pin_name)
                rec[net].put(sig, 0)
                if graph.loads.get(net):
                    graph.warnings.append(f"{ref}: with frames, blocks after it only see its output "
                                          "in the last frame (run without frame= for a full result)")
    loops = {r: b.loop_status for r, b in graph.blocks.items() if getattr(b, "loop_status", None) is not None}
    warnings = graph.warnings + [w for b in graph.blocks.values() for w in b.warnings]
    result = Result(graph, settings, {net: r.signal() for net, r in rec.items()}, warnings)
    result.notes = notes
    result.loops = loops
    result.measurements = {r: b.measurement for r, b in graph.blocks.items()
                           if getattr(b, "measurement", None) is not None}
    return result
