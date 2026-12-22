"""Subsystem blocks: one diagram used as a block in another."""

import json

import numpy as np
import pytest
from helpers import element, source

import rfsim
from rfsim.budget import cascade
from rfsim.sweep import run_sweep

SIM = ".sim fs=100k tstop=5m noise=0"


def save(path, *elements, directives=SIM, title=""):
    nets = sorted({p["net"] for e in elements for p in e["pins"]})
    path.write_text(json.dumps({"format": "schemcap-circuit", "version": 1, "title": title or path.stem, "ground": "0",
                                "nets": nets, "elements": list(elements), "directives": directives}))
    return path


def io(a, b):
    return [("in", a), ("out", b)]


@pytest.fixture
def strip(tmp_path):
    """IF strip: filter and amplifier, with a test source on its input."""
    return save(tmp_path / "strip.json", source("V1", "IN", "10M", -20),
                element("X1", "bpf", io("IN", "N001"), f0="10M", bw="1M"),
                element("A1", "rf_amp", io("N001", "out"), gain=20, nf=3, oip3=40))


def flat_and_nested(tmp_path):
    top = save(tmp_path / "top.json", source("V1", "A", "10M", -40),
               element("U1", "subsys", io("A", "B"), file="strip.json"),
               element("U2", "subsys", io("B", "C"), file="strip.schx", params="A1.gain=10, X1.bw=2M"))
    flat = save(tmp_path / "flat.json", source("V1", "A", "10M", -40),
                element("X1", "bpf", io("A", "n1"), f0="10M", bw="1M"),
                element("A1", "rf_amp", io("n1", "B"), gain=20, nf=3, oip3=40),
                element("X2", "bpf", io("B", "n2"), f0="10M", bw="2M"),
                element("A2", "rf_amp", io("n2", "C"), gain=10, nf=3, oip3=40))
    return top, flat


def test_matches_the_same_chain_drawn_flat(tmp_path, strip):
    top, flat = flat_and_nested(tmp_path)
    a, b = rfsim.run(top), rfsim.run(flat)
    np.testing.assert_allclose(a.nets["C"].comps[10e6], b.nets["C"].comps[10e6], atol=1e-12)
    assert a.tone_dbm("C", 10e6) == pytest.approx(-10, abs=0.02)
    assert [s.refdes for s in cascade(a)] == ["V1", "U1.X1", "U1.A1", "U2.X1", "U2.A1"]
    assert cascade(a)[-1].cum_nf_db == pytest.approx(cascade(b)[-1].cum_nf_db)
    assert "U1.N001" in a.nets and a.graph.netlist.subsystems["U1"].file.endswith("strip.json")
    # the strip still runs by itself from its test source, which is left out inside the top diagram
    assert rfsim.run(strip).tone_dbm("out", 10e6) == pytest.approx(0, abs=0.02)
    assert sum("test source" in n for n in a.notes) == 2 and "U1.V1" not in a.graph.blocks


def test_nested_two_deep_with_files_in_folders(tmp_path):
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "pad.s2p").write_text("# MHz S DB\n1 -99 0 -6 0 -6 0 -99 0\n100 -99 0 -6 0 -6 0 -99 0\n")
    save(tmp_path / "parts" / "pad.json", element("X1", "sparam2", [("1", "in"), ("2", "out"), ("gnd", "0")],
                                                   file="pad.s2p"))
    save(tmp_path / "mid.json", element("U1", "subsys", io("in", "m"), file="parts/pad.json"),
         element("A1", "rf_amp", io("m", "out"), gain=10))
    top = save(tmp_path / "top.json", source("V1", "A", "10M", 0),
               element("U7", "subsys", io("A", "B"), file="mid", params="A1.gain=16"))
    res = rfsim.run(top)
    assert res.tone_dbm("B", 10e6) == pytest.approx(10, abs=0.02)
    subs = res.graph.netlist.subsystems
    assert set(subs) == {"U7", "U7.U1"} and [p.net for p in subs["U7.U1"].pins] == ["A", "U7.m"]
    assert len(res.graph.netlist.files) == 2


def test_oscillator_and_lo_pins(tmp_path):
    save(tmp_path / "osc.json", source("V1", "out", "110M", 7))
    save(tmp_path / "conv.json", element("MX1", "mixer", [("in", "in"), ("lo", "lo"), ("out", "m")], gain=-6, nf=6),
         element("X1", "lpf", io("m", "out"), f0="20M", order=5))
    top = save(tmp_path / "top.json", source("V1", "A", "100M", -20), element("U1", "subsys_src", [("out", "L")],
                                                                               file="osc.json"),
               element("U2", "subsys_lo", [("in", "A"), ("lo", "L"), ("out", "B")], file="conv.json"))
    res = rfsim.run(top)
    assert res.tone_dbm("B", 10e6) == pytest.approx(-26, abs=0.1)
    assert "U1.V1" in res.graph.blocks  # an oscillator is not a test source


def test_custom_symbol_with_its_own_pin_names(tmp_path):
    save(tmp_path / "x.json", element("A1", "rf_amp", io("rf", "if"), gain=10))
    top = save(tmp_path / "top.json", source("V1", "A", "10M", 0),
               element("Q1", "my_receiver", [("RF", "A"), ("IF", "B")], file="x.json"))
    assert rfsim.run(top).tone_dbm("B", 10e6) == pytest.approx(10, abs=0.01)


def test_sweep_reaches_inside(tmp_path, strip):
    top, _ = flat_and_nested(tmp_path)
    res = run_sweep(top, {"U2.A1.gain": [0, 10]}, ["power(C)", "power(U1.N001)"])
    np.testing.assert_allclose(res.column("power(C)"), [-20, -10], atol=0.02)
    np.testing.assert_allclose(res.column("power(U1.N001)"), -40, atol=0.02)


def test_mistakes_are_reported(tmp_path, strip):
    def top(**props):
        return save(tmp_path / "top.json", source("V1", "A", "10M", 0), element("U1", "subsys", io("A", "B"), **props))

    with pytest.raises(ValueError, match="no file"):
        rfsim.run(top())
    with pytest.raises(FileNotFoundError, match="export"):
        rfsim.run(top(file="nope.schx"))
    with pytest.raises(ValueError, match="no block 'A9'"):
        rfsim.run(top(file="strip.json", params="A9.gain=1"))
    with pytest.raises(ValueError, match="contains itself"):
        save(tmp_path / "loop.json", element("U1", "subsys", io("in", "out"), file="loop.json"))
        rfsim.run(top(file="loop.json"))
    save(tmp_path / "noport.json", element("A1", "rf_amp", io("in", "N002"), gain=1))
    with pytest.raises(ValueError, match="no net labelled 'out'"):
        rfsim.run(top(file="noport.json"))
