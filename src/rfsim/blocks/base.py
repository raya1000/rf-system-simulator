"""Block base class and registry keyed by the front end's element ``type``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..netlist import Element
from ..signal import Signal
from ..units import parse_value

IN, OUT, LO, REF = "in", "out", "lo", "ref"

REGISTRY: dict[str, type["Block"]] = {}


def register(type_name: str):
    def deco(cls):
        REGISTRY[type_name] = cls
        cls.type_name = type_name
        return cls

    return deco


@dataclass
class Settings:
    fs: float = 100e3  # envelope sample rate, Hz
    tstop: float = 10e-3  # record length, s
    noise: bool = True
    seed: int = 1
    z0: float = 50.0
    frame: int = 0  # samples per frame; 0 = whole record in one frame
    fmax: float = 0.0  # highest carrier kept; 0 = set by the planner
    floor_dbm: float = -200.0  # nonlinear products below this are dropped
    settle: float = 0.0  # s at the start of the record that plots and tone_dbm skip by default
    mode: str = "envelope"  # or "passband": real RF sampled directly at a high fs
    base_dir: str = ""  # folder of the diagram, for relative data files
    fs_given: bool = False  # set when fs came from the diagram or the caller
    tstop_given: bool = False
    rng: np.random.Generator | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return max(1, int(round(self.fs * self.tstop)))

    def noise_rng(self) -> np.random.Generator | None:
        if not self.noise:
            return None
        if self.rng is None:
            self.rng = np.random.default_rng(self.seed)
        return self.rng


class Block:
    """A behavioral block. Subclasses declare ``ports`` (pin name -> role)."""

    type_name = ""
    ports: dict[str, str] = {}
    aliases: dict[str, str] = {}  # other pin spellings schematic-capture may export -> canonical name
    defaults: dict[str, float | str] = {}
    choices: dict[str, tuple[str, ...]] = {}  # the only values a parameter accepts, for drop-down menus
    aux_ports: tuple[str, ...] = ()  # outputs beside the signal path, such as a control voltage
    regenerates = False  # the output is a new signal; the RF budget starts afresh from it
    passive = False  # True: the budget takes the measured loss as noise figure

    def __init__(self, element: Element, settings: Settings):
        self.element = element
        self.refdes = element.refdes
        self.settings = settings
        self.warnings: list[str] = []
        self.copied_from = ""  # block that parameters left blank were copied from
        self.params_read: set[str] = set()  # lets a sweep report a misspelt parameter
        self.t0 = 0.0  # start time of the current frame
        self.n = settings.n  # samples in the current frame

    def begin_frame(self, t0: float, n: int) -> None:
        """Called by the engine before each ``process``. State persists between frames."""
        self.t0 = t0
        self.n = n

    # -- parameters -------------------------------------------------------
    def has(self, name: str) -> bool:
        self.params_read.add(name)
        return name in self.element.props and str(self.element.props[name]).strip() != ""

    def num(self, name: str, default: float | None = None) -> float:
        if self.has(name):
            return parse_value(self.element.props[name])
        if default is None and name in self.defaults:
            default = self.defaults[name]
        if default is None:
            raise KeyError(f"{self.refdes}: missing parameter {name!r}")
        return float(default)

    def flag(self, name: str, default: bool = False) -> bool:
        """Boolean parameter: accepts true/false, yes/no, on/off and numbers."""
        if not self.has(name):
            raw = self.defaults.get(name, default)
            return bool(raw) if not isinstance(raw, str) else raw.strip().lower() in ("1", "true", "yes", "on")
        raw = str(self.element.props[name]).strip().lower()
        if raw in ("true", "yes", "on"):
            return True
        if raw in ("false", "no", "off"):
            return False
        return parse_value(raw) != 0

    def text(self, name: str, default: str = "") -> str:
        if self.has(name):
            return str(self.element.props[name]).strip()
        return str(self.defaults.get(name, default))

    def copy_params(self, source: "Block", names) -> None:
        """Take the values of parameters left blank here from ``source``."""
        props = dict(self.element.props)
        for name in names:
            if not self.has(name) and source.has(name):
                props[name] = source.element.props[name]
                self.copied_from = source.refdes
        self.element = replace(self.element, props=props)

    def warn(self, msg: str) -> None:
        msg = f"{self.refdes}: {msg}"
        if msg not in self.warnings:
            self.warnings.append(msg)

    def unused_inputs(self) -> tuple[str, ...]:
        """Input pins this block ignores with its present parameters. They may be left open."""
        return ()

    # -- simulation -------------------------------------------------------
    def process(self, inputs: dict[str, Signal]) -> dict[str, Signal]:
        raise NotImplementedError

    # -- budget -----------------------------------------------------------
    def nf_db(self, f: float) -> float:
        """Noise figure used by the cascade budget."""
        return 0.0

    def iip3_dbm(self) -> float:
        """Input IP3 for the cascade budget (inf = linear)."""
        return float("inf")

    def max_harmonic(self) -> int:
        """Highest multiple of an input frequency this block can create (planner hint)."""
        return 1

    def canonical(self, pin_name: str) -> str:
        """The block's own name for a pin, resolving export aliases."""
        return self.aliases.get(pin_name, pin_name)

    def pin_role(self, pin_name: str) -> str:
        return self.ports.get(self.canonical(pin_name), REF)

    def pin_net(self, canonical_name: str) -> str:
        """Net attached to the pin with this canonical name."""
        for p in self.element.pins:
            if self.canonical(p.name) == canonical_name:
                return p.net
        raise KeyError(f"{self.refdes} has no pin {canonical_name!r}")
