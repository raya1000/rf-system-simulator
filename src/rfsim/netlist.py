"""Reader for the schematic-capture ``schemcap-circuit`` JSON format."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_FORMAT = "schemcap-circuit"


@dataclass
class Pin:
    number: int
    name: str
    net: str


@dataclass
class Element:
    refdes: str
    type: str
    pins: list[Pin]
    props: dict[str, str] = field(default_factory=dict)

    def pin(self, name: str) -> Pin:
        for p in self.pins:
            if p.name == name:
                return p
        raise KeyError(f"{self.refdes} has no pin named {name!r}")


@dataclass
class Netlist:
    title: str
    ground: str
    nets: list[str]
    elements: list[Element]
    directives: str = ""
    subsystems: dict = field(default_factory=dict)  # full refdes -> hierarchy.Subsystem, after flatten()
    files: list[str] = field(default_factory=list)  # sub-diagrams read by flatten()
    notes: list[str] = field(default_factory=list)

    def element(self, refdes: str) -> Element:
        for e in self.elements:
            if e.refdes == refdes:
                return e
        raise KeyError(refdes)


def parse(data: dict) -> Netlist:
    fmt = data.get("format")
    if fmt != SUPPORTED_FORMAT:
        raise ValueError(f"expected format {SUPPORTED_FORMAT!r}, got {fmt!r}")
    elements = []
    for raw in data.get("elements", []):
        pins = [Pin(int(p["number"]), str(p["name"]), str(p["net"])) for p in raw.get("pins", [])]
        props = {str(k): str(v) for k, v in (raw.get("props") or {}).items()}
        elements.append(Element(raw["refdes"], raw["type"], pins, props))
    return Netlist(
        title=data.get("title", ""),
        ground=str(data.get("ground", "0")),
        nets=[str(n) for n in data.get("nets", [])],
        elements=elements,
        directives=data.get("directives", "") or "",
    )


def load(path: str | Path) -> Netlist:
    with open(path, encoding="utf-8") as fh:
        return parse(json.load(fh))
