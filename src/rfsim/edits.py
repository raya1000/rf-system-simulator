"""Parameter edits: try values out on a diagram, then save them to its files.

An edit set is a dict of ``"REF.param"`` to text, for example ``{"A1.gain": "12",
"U2.X1.f0": "10.7Meg"}``. :func:`load_edited` gives the netlist with the edits
applied and leaves the files alone. :func:`save_edits` writes the same change to
the JSON circuit and to the schematic (``.schx``) it was exported from.

A block inside a subsystem belongs to a diagram that may be used several times,
so its edit is stored in the ``params`` of the subsystem block in the top
diagram and changes that copy only.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .hierarchy import join_params, split_params
from .netlist import Netlist, parse
from .units import parse_value

SCHEMATIC_FORMAT = "schemcap-schematic"
_CAPITAL_M = re.compile(r"^(\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*)M(?![eE][gG])([A-Za-z]*\s*)$")


def split_ref(target: str) -> tuple[str, str]:
    ref, _, prop = target.rpartition(".")
    if not ref or not prop:
        raise ValueError(f"an edit must name REF.param, got {target!r}")
    return ref, prop


def spell_mega(text: str) -> str:
    """``100M`` -> ``100Meg``. Both are mega here, but schematic-capture and SPICE
    read a bare M as milli, so saved values use the spelling all of them agree on."""
    return _CAPITAL_M.sub(r"\1Meg\2", text)


def _by_block(edits: dict[str, str], refs: set[str]) -> dict[str, dict[str, str]]:
    """Property changes per block of the top diagram; inner edits stay under their
    subsystem block, keyed by their path below it (``A1.gain``)."""
    out: dict[str, dict[str, str]] = {}
    for target, value in edits.items():
        ref, prop = split_ref(target)
        if ref in refs:
            out.setdefault(ref, {})[prop] = value
            continue
        top = next((r for r in refs if ref.startswith(r + ".")), None)
        if top is None:
            raise KeyError(f"{target}: the diagram has no block {ref!r}")
        out.setdefault(top, {})[target[len(top) + 1:]] = value
    return out


def _change(props: dict[str, str], changes: dict[str, str]) -> None:
    """Apply one block's changes to its property dict in place."""
    inner = {k: v for k, v in changes.items() if "." in k}
    props.update({k: v for k, v in changes.items() if "." not in k})
    if inner:
        props["params"] = join_params({**split_params(props.get("params", "")), **inner})


def edit_circuit(data: dict, edits: dict[str, str]) -> dict:
    """Apply ``edits`` to the dict of a ``schemcap-circuit`` file, in place."""
    elements = {e["refdes"]: e for e in data.get("elements", [])}
    for ref, changes in _by_block(edits, set(elements)).items():
        _change(elements[ref].setdefault("props", {}), changes)
    return data


def load_edited(path: str | Path, edits: dict[str, str] | None = None) -> Netlist:
    """The diagram at ``path`` with ``edits`` applied; nothing is written."""
    with open(path, encoding="utf-8") as fh:
        return parse(edit_circuit(json.load(fh), edits or {}))


# ---------------------------------------------------------------- saving
@dataclass
class Saved:
    files: list[Path] = field(default_factory=list)
    problem: str = ""  # why the schematic was not updated, if it was not


def schematic_for(json_path: str | Path) -> Path | None:
    """The ``.schx`` a JSON circuit was exported from (same name, same folder)."""
    path = Path(json_path).with_suffix(".schx")
    return path if path.exists() else None


def _write(path: Path, data: dict, ascii_only: bool) -> None:
    """Replace ``path`` in one step, so a program watching it never reads half a file."""
    text = json.dumps(data, indent=2, ensure_ascii=ascii_only) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_edits(json_path: str | Path, edits: dict[str, str]) -> Saved:
    """Write ``edits`` to the schematic and the JSON circuit.

    The schematic is checked before anything is written: if a block is missing
    from it (a part placed but not saved yet), only the JSON is updated and
    ``problem`` says so."""
    json_path = Path(json_path)
    circuit = json.loads(json_path.read_text(encoding="utf-8"))
    edit_circuit(circuit, edits)  # raises before writing if an edit does not fit
    out = Saved()
    schx = schematic_for(json_path)
    if schx is None:
        out.problem = f"there is no {json_path.with_suffix('.schx').name} beside the JSON file"
    else:
        try:
            sheet = json.loads(schx.read_text(encoding="utf-8"))
            if sheet.get("format") != SCHEMATIC_FORMAT:
                raise ValueError(f"{schx.name} is not a schematic-capture file")
            parts = {c.get("refdes"): c for c in sheet.get("components", []) if c.get("refdes")}
            missing = [r for r in _by_block(edits, {e["refdes"] for e in circuit["elements"]}) if r not in parts]
            if missing:
                raise ValueError(f"{schx.name} has no {', '.join(missing)}; save it in schematic-capture first")
            for ref, changes in _by_block(edits, set(parts)).items():
                _change(parts[ref].setdefault("props", {}), changes)
            _write(schx, sheet, ascii_only=False)
            out.files.append(schx)
        except (OSError, ValueError) as exc:
            out.problem = str(exc)
    _write(json_path, circuit, ascii_only=True)
    out.files.append(json_path)
    return out


# ---------------------------------------------------------------- what to show
@dataclass
class Param:
    """One row of a parameter table."""

    key: str
    value: str  # as set in the diagram; "" when unset
    label: str = ""
    unit: str = ""
    default: str = ""  # the value the simulator uses when unset
    origin: str = "default"  # where that value comes from
    choices: list[str] = field(default_factory=list)
    optional: bool = False  # a parameter with choices may also be left blank
    numeric: bool = False
    used: bool = True  # False: the last run did not read it

    def problem(self, text: str) -> str:
        """Why ``text`` cannot be this parameter's value, or ""."""
        if not self.numeric or not text.strip():
            return ""
        try:
            parse_value(text)
        except ValueError:
            return f"{self.key} needs a number, such as 10, 1.5k or 10.7Meg"
        return ""


def symbol_props(json_path: str | Path, ref: str) -> dict[str, dict]:
    """Labels, units and choices for a block's properties, from the symbol copies in the
    schematic beside ``json_path``. Empty when there is no schematic."""
    schx = schematic_for(json_path)
    if schx is None:
        return {}
    try:
        sheet = json.loads(schx.read_text(encoding="utf-8"))
        part = next(c for c in sheet["components"] if c.get("refdes") == ref)
        return {p["key"]: p for p in sheet["symbols"][part["symbol"]].get("props", [])}
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return {}


def _default_text(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return v if isinstance(v, str) else f"{v:g}"


def parameters(graph, ref: str, json_path: str | Path) -> list[Param]:
    """Parameters of a block or subsystem in a finished run's graph: those in the
    diagram first, then others the simulator would use, with their defaults."""
    from .sweep import _NUMERIC

    netlist = graph.netlist
    if ref in netlist.subsystems:
        sub = netlist.subsystems[ref]
        return [Param("file", sub.props.get("file", ""), "Sub-diagram"),
                Param("params", sub.props.get("params", ""), "Changes to this copy, e.g. A1.gain=20")]
    el, blk = netlist.element(ref), graph.blocks[ref]
    parent, _, name = ref.rpartition(".")
    info = symbol_props(netlist.subsystems[parent].file if parent in netlist.subsystems else json_path, name)
    keys = list(el.props) + [k for k in (*blk.choices, *blk.defaults) if k not in el.props]
    keys = list(dict.fromkeys(keys))
    out = []
    for key in keys:
        meta, value = info.get(key, {}), el.props.get(key, "")
        default = _default_text(blk.defaults[key]) if key in blk.defaults else ""
        copied = "" if value.strip() else str(blk.element.props.get(key, "")).strip()
        # the simulator's own list wins: the schematic may hold an older symbol without one
        choices = list(blk.choices.get(key) or meta.get("choices") or [])
        numeric = bool(meta.get("numeric")) if meta else bool(_NUMERIC.match(value.strip() or default))
        out.append(Param(key, value, meta.get("label", ""), meta.get("unit", ""), copied or default,
                         f"from {blk.copied_from}" if copied else "default", choices,
                         not meta.get("required") and not meta.get("default"), numeric, key in blk.params_read))
    return out
