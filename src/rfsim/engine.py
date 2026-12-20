"""Turn a netlist into a block graph, order it, and run it."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field

from .blocks import IN, LO, OUT, REGISTRY, Block, Settings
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
        return [n for n in self.nets_in_order() if not self.loads.get(n)]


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
    if "tstop" in opts:
        s.tstop = parse_value(opts["tstop"])
    if "noise" in opts:
        s.noise = opts["noise"].lower() not in ("0", "off", "false", "no")
    if "seed" in opts:
        s.seed = int(parse_value(opts["seed"]))
    for k, v in overrides.items():
        if v is not None:
            setattr(s, k, v)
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
        blk = cls(el, settings)
        blocks[el.refdes] = blk
        for pin in el.pins:
            role = blk.pin_role(pin.name)
            if pin.net == netlist.ground:
                if role in (IN, LO, OUT):
                    warnings.append(f"{el.refdes}.{pin.name} is tied to ground")
                continue
            if role == OUT:
                if pin.net in driver:
                    other = driver[pin.net]
                    raise ValueError(f"net {pin.net} has two drivers: {other[0]}.{other[1]} and {el.refdes}.{pin.name}")
                driver[pin.net] = (el.refdes, pin.name)
            elif role in (IN, LO):
                loads.setdefault(pin.net, []).append((el.refdes, pin.name))
    for net, users in loads.items():
        if net not in driver:
            warnings.append(f"net {net} has no driver (used by {', '.join(r for r, _ in users)})")

    # Kahn topological sort on block dependencies
    deps = {ref: set() for ref in blocks}
    for net, users in loads.items():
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

    def signal(self, net: str) -> Signal:
        return self.nets[net]

    def report(self, min_dbm: float = -200.0) -> str:
        lines = [f"Envelope fs = {self.settings.fs:g} Hz, {self.settings.n} samples, "
                 f"noise {'on' if self.settings.noise else 'off'}"]
        for net in self.graph.nets_in_order():
            lines.append(self.graph.net_label(net))
            for fc, p in self.nets[net].table():
                if p >= min_dbm:
                    lines.append(f"    {fc / 1e6:12.6f} MHz  {p:8.2f} dBm")
        for w in self.warnings:
            lines.append(f"warning: {w}")
        return "\n".join(lines)


def run_netlist(netlist: Netlist, **overrides) -> Result:
    settings = settings_from(netlist, **overrides)
    graph = build(netlist, settings)
    nets: dict[str, Signal] = {}
    empty = Signal(settings.fs, settings.n, settings.z0)
    for ref in graph.order:
        blk = graph.blocks[ref]
        inputs = {}
        for pin in blk.element.pins:
            if blk.pin_role(pin.name) in (IN, LO) and pin.net != graph.netlist.ground:
                inputs[pin.name] = nets.get(pin.net, empty)
        outputs = blk.process(inputs)
        for pin_name, sig in outputs.items():
            nets[blk.element.pin(pin_name).net] = sig
    warnings = graph.warnings + [w for b in graph.blocks.values() for w in b.warnings]
    return Result(graph, settings, nets, warnings)
