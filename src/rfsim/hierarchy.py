"""Hierarchical blocks: a block that stands for another diagram.

A subsystem block names a diagram in its ``file`` property. Before a run,
:func:`flatten` replaces it with that diagram's blocks, so the engine, the
budget and the plots see one flat netlist:

* each pin joins the net of the same name inside the sub-diagram, so a net
  labelled ``in`` there is what the block's ``in`` pin connects to;
* inner blocks and nets are prefixed with the block's designator: ``U1.A1``,
  ``U1.N002``. Diagrams can be nested to any depth;
* ``params`` overrides inner parameters for one instance, for example
  ``A1.gain=20 X1.f0=10.7M``;
* a source inside the sub-diagram that drives one of its input nets is a test
  source: it is dropped when the outer diagram drives that pin, so the same
  file can be simulated by itself.
"""

from __future__ import annotations

import copy
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from .blocks import IN, LO, OUT, REGISTRY
from .netlist import Element, Netlist, Pin, load

DIAGRAM_SUFFIXES = (".json", ".schx")


@dataclass
class Subsystem:
    """One subsystem block, kept so that viewers can draw it as a unit."""

    refdes: str  # full path, e.g. "U1.U2"
    type: str
    title: str
    file: str
    pins: list[Pin]
    props: dict[str, str]


def is_subsystem(el: Element) -> bool:
    """True for ``subsys*`` types, and for any unknown block whose ``file`` is a diagram,
    so custom symbols with their own pin names work too."""
    if el.type in REGISTRY:
        return False
    return el.type.lower().startswith("subsys") or el.props.get("file", "").lower().endswith(DIAGRAM_SUFFIXES)


def diagram_path(el: Element, folder: Path) -> Path:
    """The JSON file behind a subsystem block (a ``.schx`` stands for its exported JSON)."""
    name = el.props.get("file", "").strip()
    if not name:
        raise ValueError(f"{el.refdes}: the subsystem has no file; set it to the sub-diagram's name")
    path = Path(name)
    if not path.is_absolute():
        path = folder / path
    path = path.with_suffix(".json") if path.suffix.lower() in ("", ".schx") else path
    if not path.exists():
        raise FileNotFoundError(f"{el.refdes}: sub-diagram {path} not found "
                                "(export the sub-schematic to JSON from schematic-capture)")
    return path.resolve()


def flatten(netlist: Netlist, base_dir: str | Path = "") -> Netlist:
    """Expand every subsystem block. A flat netlist comes back unchanged."""
    if not any(is_subsystem(e) for e in netlist.elements):
        return netlist
    out = copy.copy(netlist)
    out.subsystems, out.files, out.notes = dict(netlist.subsystems), list(netlist.files), list(netlist.notes)
    test_sources: set[str] = set()
    out.elements = _expand(netlist, Path(base_dir or "."), "", out, test_sources, ())
    _drop_test_sources(out, test_sources)
    nets = dict.fromkeys(netlist.nets)
    nets.update(dict.fromkeys(p.net for e in out.elements for p in e.pins))
    out.nets = list(nets)
    return out


def _expand(netlist: Netlist, folder: Path, prefix: str, top: Netlist, test_sources: set[str],
            stack: tuple[Path, ...]) -> list[Element]:
    """Elements of ``netlist`` with its own subsystems expanded, named relative to it."""
    elements: list[Element] = []
    for el in netlist.elements:
        if not is_subsystem(el):
            elements.append(el)
            continue
        full = prefix + el.refdes
        path = diagram_path(el, folder)
        if path in stack:
            chain = " -> ".join(p.name for p in (*stack, path))
            raise ValueError(f"{full}: diagram contains itself ({chain})")
        sub = load(path)
        if str(path) not in top.files:
            top.files.append(str(path))
        ports = _match_ports(full, el, sub, netlist.ground, path)

        def outer(net: str, ref=el.refdes, sub=sub, ports=ports) -> str:
            if net == sub.ground:
                return netlist.ground
            return ports.get(net, f"{ref}.{net}")

        first = len(top.subsystems)
        inner = _expand(sub, path.parent, full + ".", top, test_sources, (*stack, path))
        for s in list(top.subsystems.values())[first:]:  # nested subsystems: their pins sit on our nets
            s.pins = [Pin(p.number, p.name, outer(p.net)) for p in s.pins]
        _apply_params(full, el, inner)
        for e in inner:
            if _source_net(e) in ports:
                test_sources.add(f"{full}.{e.refdes}")
            props = dict(e.props)
            name = props.get("file", "").strip()
            if name and not Path(name).is_absolute():  # data files sit beside the sub-diagram
                props["file"] = str(path.parent / name)
            elements.append(Element(f"{el.refdes}.{e.refdes}", e.type,
                                    [Pin(p.number, p.name, outer(p.net)) for p in e.pins], props))
        top.subsystems[full] = Subsystem(full, el.type, sub.title or path.stem, str(path), list(el.pins), dict(el.props))
    return elements


def _match_ports(full: str, el: Element, sub: Netlist, ground: str, path: Path) -> dict[str, str]:
    """Inner net name -> outer net, by pin name (upper and lower case are the same)."""
    names = {n.lower(): n for n in sub.nets}
    names.update({p.net.lower(): p.net for e in sub.elements for p in e.pins})
    ports: dict[str, str] = {}
    for pin in el.pins:
        inner = names.get(pin.name.lower())
        if inner is None:
            if pin.net == ground:  # a ground pin needs no counterpart
                continue
            have = ", ".join(sorted(n for n in names.values() if n != sub.ground))
            raise ValueError(f"{full}: {path.name} has no net labelled {pin.name!r} for the pin of that name "
                             f"(its nets: {have})")
        if inner != sub.ground:
            ports[inner] = pin.net
    return ports


def split_params(text: str) -> dict[str, str]:
    """``"A1.gain=20, X1.type='Bessel'"`` -> ``{"A1.gain": "20", "X1.type": "Bessel"}``.
    Entries are separated by blanks, commas or semicolons; quotes protect those in a value."""
    lex = shlex.shlex(text, posix=True, punctuation_chars=False)
    lex.whitespace, lex.whitespace_split, lex.commenters = " \t\r\n,;", True, ""
    out = {}
    for tok in lex:
        target, eq, value = tok.partition("=")
        if not eq or "." not in target:
            raise ValueError(f"params must look like A1.gain=20, got {tok!r}")
        out[target] = value
    return out


def join_params(params: dict[str, str]) -> str:
    """The inverse of :func:`split_params`."""
    def quote(v: str) -> str:
        if not re.search(r"[\s,;'\"\\]", v):
            return v
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'

    return " ".join(f"{k}={quote(v)}" for k, v in params.items())


def _apply_params(full: str, el: Element, inner: list[Element]) -> None:
    try:
        params = split_params(el.props.get("params", ""))
    except ValueError as exc:
        raise ValueError(f"{full}: {exc}") from None
    by_ref = {e.refdes: k for k, e in enumerate(inner)}
    for target, value in params.items():
        ref, _, prop = target.rpartition(".")
        if ref not in by_ref:
            raise ValueError(f"{full}: params sets {target}, but the sub-diagram has no block {ref!r}")
        e = inner[by_ref[ref]]
        inner[by_ref[ref]] = Element(e.refdes, e.type, e.pins, {**e.props, prop: value})


def _roles(el: Element) -> list[tuple[str, str]]:
    """(role, net) of each signal pin, from the block class."""
    cls = REGISTRY.get(el.type)
    if cls is None:
        return []
    blk = object.__new__(cls)  # pin roles need no parameters, so skip a full set-up
    blk.element = el
    return [(blk.pin_role(p.name), p.net) for p in el.pins]


def _source_net(el: Element) -> str | None:
    """The net a pure signal source drives, or None for any other block."""
    roles = _roles(el)
    if any(r in (IN, LO) for r, _ in roles):
        return None
    outs = [n for r, n in roles if r == OUT]
    return outs[0] if len(outs) == 1 else None


def _drop_test_sources(netlist: Netlist, candidates: set[str]) -> None:
    drivers: dict[str, list[str]] = {}
    for e in netlist.elements:
        for role, net in _roles(e):
            if role == OUT and net != netlist.ground:
                drivers.setdefault(net, []).append(e.refdes)
    drop = set()
    for net, refs in drivers.items():
        inner = sorted((r for r in refs if r in candidates), key=lambda r: -r.count("."))
        extra = inner[: len(refs) - 1]  # deepest first, always keeping one driver
        drop.update(extra)
        for r in extra:
            keep = next(x for x in refs if x not in extra)
            netlist.notes.append(f"{r} is a test source inside its sub-diagram; {keep} drives {net} instead")
    netlist.elements = [e for e in netlist.elements if e.refdes not in drop]
