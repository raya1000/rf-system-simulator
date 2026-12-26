"""rfsim: Python RF system simulator driven by schematic-capture block diagrams."""

from __future__ import annotations

from pathlib import Path

from .engine import Result, run_netlist
from .netlist import Netlist, load

__all__ = ["run", "run_netlist", "load", "Netlist", "Result"]
__version__ = "0.2.0"
__date__ = "2026-12-26"


def run(path: str | Path, **settings) -> Result:
    """Simulate a ``schemcap-circuit`` JSON file. Keyword settings override
    the file's ``.sim`` directive: ``fs``, ``tstop``, ``noise``, ``seed``."""
    settings.setdefault("base_dir", str(Path(path).resolve().parent))
    return run_netlist(load(path), **settings)
