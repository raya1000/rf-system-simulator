"""rfsim: Python RF system simulator driven by schematic-capture block diagrams."""

from __future__ import annotations

from pathlib import Path

from .engine import Result, run_netlist
from .netlist import Netlist, load

__all__ = ["run", "run_netlist", "load", "Netlist", "Result"]
__version__ = "0.1.0"


def run(path: str | Path, **settings) -> Result:
    """Simulate a ``schemcap-circuit`` JSON file. Keyword settings override
    the file's ``.sim`` directive: ``fs``, ``tstop``, ``noise``, ``seed``."""
    return run_netlist(load(path), **settings)
