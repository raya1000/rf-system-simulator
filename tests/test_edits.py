"""Parameter edits: applied in memory, then saved to the circuit and the schematic."""

import json
import shutil
from pathlib import Path

import pytest

import rfsim
from rfsim.digital import DATA_PATTERNS, EXTERNAL, SCHEMES
from rfsim.edits import load_edited, parameters, save_edits, spell_mega
from rfsim.engine import run_netlist
from rfsim.hierarchy import join_params, split_params

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def schematic(path, circuit, symbols=None):
    """A minimal .schx holding the parts of a circuit file."""
    parts = [{"id": f"c{i}", "symbol": e["type"], "at": [i * 100, 0], "rotation": 0, "mirror": False,
              "refdes": e["refdes"], "props": dict(e["props"])} for i, e in enumerate(circuit["elements"])]
    path.write_text(json.dumps({"format": "schemcap-schematic", "version": 1, "title": "Größe", "components": parts,
                                "wires": [{"id": "w1"}], "symbols": symbols or {}}, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def receiver(tmp_path):
    for f in ("receiver.json", "front_end.json", "if_strip.json", "lna.s2p", "crystal_filter_10m7.s2p"):
        shutil.copy(EXAMPLES / f, tmp_path)
    return tmp_path / "receiver.json"


def run(path, edits=None):
    return run_netlist(load_edited(path, edits), base_dir=str(path.parent), noise=False)


def test_params_text_round_trip():
    text = "A1.gain=20, X1.f0=10.7Meg; X2.paths=\"0:0, 250u:-6\" U1.A1.nf="
    params = split_params(text)
    assert params == {"A1.gain": "20", "X1.f0": "10.7Meg", "X2.paths": "0:0, 250u:-6", "U1.A1.nf": ""}
    odd = {"A1.file": 'C:\\my "data"\\x.s2p', **params}
    assert split_params(join_params(odd)) == odd


def test_capital_m_is_saved_as_meg():
    assert [spell_mega(t) for t in ("100M", "10.7 M", "1.5MHz", "100Meg", "5m", "10k", "MSK")] == [
        "100Meg", "10.7 Meg", "1.5MegHz", "100Meg", "5m", "10k", "MSK"]


def test_edits_change_the_run_but_not_the_file(receiver):
    before = receiver.read_bytes()
    base, edited = run(receiver), run(receiver, {"V1.power": "-70", "U2.A1.gain": "25"})
    assert edited.tone_dbm("IFOUT", 10.7e6) - base.tone_dbm("IFOUT", 10.7e6) == pytest.approx(10 - 5, abs=0.02)
    assert receiver.read_bytes() == before
    assert edited.graph.netlist.element("U3.A1").props["gain"] == "20"  # the other copy is untouched
    with pytest.raises(KeyError, match="A9"):
        load_edited(receiver, {"A9.gain": "1"})


def test_saving_updates_circuit_and_schematic_alike(receiver):
    circuit = json.loads(receiver.read_text())
    schx = receiver.with_suffix(".schx")
    schematic(schx, circuit)
    edits = {"V1.power": "-70", "U3.A1.gain": "12", "U3.A1.nf": "2"}
    want = run(receiver, edits).tone_dbm("IFOUT", 10.7e6)
    saved = save_edits(receiver, edits)
    assert [f.name for f in saved.files] == ["receiver.schx", "receiver.json"] and not saved.problem
    sheet = json.loads(schx.read_text(encoding="utf-8"))
    parts = {c["refdes"]: c for c in sheet["components"]}
    assert parts["V1"]["props"]["power"] == "-70"
    assert parts["U3"]["props"]["params"] == "A1.gain=12 A1.nf=2"  # the old override is replaced, not repeated
    assert sheet["title"] == "Größe" and sheet["wires"] == [{"id": "w1"}]  # the rest is kept
    assert run(receiver).tone_dbm("IFOUT", 10.7e6) == pytest.approx(want, abs=1e-6)
    assert (receiver.parent / "if_strip.json").read_bytes() == (EXAMPLES / "if_strip.json").read_bytes()
    assert not list(receiver.parent.glob("*.tmp"))


def test_saving_without_a_matching_schematic_says_so(receiver):
    assert "no receiver.schx" in save_edits(receiver, {"V1.power": "-71"}).problem
    circuit = json.loads(receiver.read_text())
    circuit["elements"] = [e for e in circuit["elements"] if e["refdes"] != "V1"]
    schx = receiver.with_suffix(".schx")
    schematic(schx, circuit)
    before = schx.read_bytes()
    saved = save_edits(receiver, {"V1.power": "-72"})
    assert "has no V1" in saved.problem and schx.read_bytes() == before
    assert json.loads(receiver.read_text())["elements"][0]["props"]["power"] == "-72"


def test_parameter_table_uses_symbol_labels_and_marks_unused(tmp_path):
    path = tmp_path / "rx.json"
    shutil.copy(EXAMPLES / "simple_rx.json", path)
    schematic(path.with_suffix(".schx"), json.loads(path.read_text()), {
        "rf_amp": {"props": [{"key": "gain", "label": "Gain", "unit": "dB", "numeric": True}]},
        "bpf": {"props": [{"key": "type", "label": "Response", "choices": ["Butterworth", "Bessel"]}]}})
    res = rfsim.run(path)
    amp = {p.key: p for p in parameters(res.graph, "A1", path)}
    assert (amp["gain"].label, amp["gain"].unit, amp["gain"].value) == ("Gain", "dB", "20")
    assert amp["gain"].used and not amp["isolation"].used
    assert amp["oip2"].value == "" and amp["oip2"].default == "inf"  # not in the diagram
    assert "number" in amp["gain"].problem("loud") and not amp["gain"].problem("1.5k") and not amp["gain"].problem("")
    flt = {p.key: p for p in parameters(res.graph, "X1", path)}
    assert flt["type"].choices == ["Butterworth", "Bessel"]


def test_digital_blocks_list_schemes_and_data_patterns(tmp_path):
    path = tmp_path / "link.json"
    shutil.copy(EXAMPLES / "qpsk_link.json", path)
    circuit = json.loads(path.read_text())
    demod = next(e["refdes"] for e in circuit["elements"] if e["type"] == "dig_demod")

    def rows(ref, edits=None):
        return {p.key: p for p in parameters(run(path, edits).graph, ref, path)}

    mod = rows("U1")
    assert mod["scheme"].choices == list(SCHEMES) and mod["scheme"].value == "qpsk"
    assert mod["data"].choices == [*DATA_PATTERNS, EXTERNAL]
    assert not mod["threshold"].used and not mod["data_delay"].used  # only for external data
    assert (mod["data"].value, mod["data"].default, mod["data"].origin) == ("", "prbs15", "default")
    rx = rows(demod, {"U1.scheme": "16qam", "U1.data": "prbs9"})  # blank: follows the modulator
    assert (rx["scheme"].value, rx["scheme"].default, rx["scheme"].origin) == ("", "16qam", "from U1")
    assert rx["data"].default == "prbs9" and rx["data"].choices == list(DATA_PATTERNS) and rx["data"].optional

    # an older symbol copy without choices does not hide the list
    schematic(path.with_suffix(".schx"), circuit, {
        "dig_mod": {"props": [{"key": "scheme", "label": "Modulation scheme", "default": "qpsk", "required": True}]}})
    scheme = rows("U1")["scheme"]
    assert scheme.label == "Modulation scheme" and scheme.choices == list(SCHEMES) and not scheme.optional


@pytest.mark.parametrize("data", DATA_PATTERNS)
def test_every_listed_data_pattern_is_received_without_errors(data):
    res = run(EXAMPLES / "qpsk_link.json", {"U1.data": data})
    (m,) = [b.measurement for b in res.graph.blocks.values() if getattr(b, "measurement", None)]
    assert m.ok and m.errors == 0


@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_listed_scheme_runs(scheme):
    res = run(EXAMPLES / "qpsk_link.json", {"U1.scheme": scheme, "U1.pulse": ""})
    (m,) = [b.measurement for b in res.graph.blocks.values() if getattr(b, "measurement", None)]
    assert m.ok and m.scheme == scheme
