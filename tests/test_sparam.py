"""Touchstone reader and S-parameter blocks against closed-form networks."""

import numpy as np
import pytest
from helpers import element, netlist, source

import rfsim
from rfsim.budget import cascade
from rfsim.touchstone import read_touchstone

QUIET = ".sim fs=100k tstop=10m noise=0"


def write_s2p(path, f, s21, s11=0, s22=0, s12=None, header="# Hz S RI R 50", tail=""):
    f = np.atleast_1d(f)
    col = [np.broadcast_to(np.asarray(v, dtype=complex), f.shape) for v in (s11, s21, s21 if s12 is None else s12, s22)]
    rows = [" ".join([f"{x:.9g}"] + [f"{c[i].real:.12g} {c[i].imag:.12g}" for c in col]) for i, x in enumerate(f)]
    path.write_text("\n".join(["! test", header, *rows, tail]) + "\n")
    return str(path)


def two_port(file, freq="10M", power=0, directives=QUIET, **props):
    return netlist(source("V1", "A", freq, power),
                   element("X1", "sparam2", [("1", "A"), ("2", "B"), ("gnd", "0")], file=file, **props),
                   directives=directives)


def test_reader_formats_and_port_order(tmp_path):
    p = tmp_path / "a.s2p"
    p.write_text("! c\n# MHz S DB R 75\n10 -20 0 -3 -90 -40 10 -15 180 ! trailing\n20 -20 0 -6 -180 -40 10 -15 180\n")
    t = read_touchstone(p)
    assert t.z0 == 75 and list(t.f) == [10e6, 20e6]
    assert t.s[0, 1, 0] == pytest.approx(10 ** (-3 / 20) * -1j)  # second pair is S21
    assert abs(t.s[0, 0, 1]) == pytest.approx(0.01)
    p = tmp_path / "b.s3p"  # default options, one matrix row per line, row order S11 S12 S13
    p.write_text("#\n1 .1 0 .2 0 .3 0\n .4 0 .5 0 .6 0\n .7 0 .8 0 .9 0\n")
    t = read_touchstone(p)
    assert t.f[0] == 1e9 and t.s[0, 0, 1].real == pytest.approx(0.2) and t.s[0, 2, 0].real == pytest.approx(0.7)
    p = tmp_path / "v2.ts"
    p.write_text("[Version] 2.0\n# GHz S RI\n[Number of Ports] 2\n[Two-Port Data Order] 12_21\n"
                 "[Number of Frequencies] 1\n[Reference]\n50 50\n[Network Data]\n1 0 0 .1 0 .9 0 0 0\n[End]\n")
    assert read_touchstone(p).s[0, 1, 0].real == pytest.approx(0.9)
    p.write_text("# GHz Z\n1 1 1\n")
    with pytest.raises(ValueError):
        read_touchstone(p)


def test_renormalization_of_a_series_resistor(tmp_path):
    """Series R: S21 = 2 z0 / (2 z0 + R), S11 = R / (2 z0 + R), in any z0."""
    r = 100.0
    f = write_s2p(tmp_path / "r.s2p", [1e6, 100e6], 150 / (150 + r), r / (150 + r), r / (150 + r),
                  header="# Hz S RI R 75")
    s = read_touchstone(f).renormalized(50.0)
    assert s[0, 1, 0] == pytest.approx(100 / 200) and s[0, 0, 0] == pytest.approx(0.5)
    res = rfsim.run_netlist(two_port(f))
    assert res.tone_dbm("B", 10e6) == pytest.approx(-6.02, abs=0.01)


def test_gain_and_phase_of_a_cable_with_coarse_data(tmp_path):
    """100 ns of delay turns 72 degrees per 2 MHz step; between points the phase must follow."""
    f = np.arange(1e6, 60e6, 2e6)
    file = write_s2p(tmp_path / "cable.s2p", f, 0.8 * np.exp(-2j * np.pi * f * 100e-9))
    res = rfsim.run_netlist(two_port(file, freq="20.37M"))
    a, b = res.nets["A"].comps[20.37e6], res.nets["B"].comps[20.37e6]
    h = np.mean(b / a)
    want = 0.8 * np.exp(-2j * np.pi * 20.37e6 * 100e-9)
    assert abs(h - want) < 1e-3


def test_narrow_filter_data_match_the_bpf_block(tmp_path):
    """A 4 kHz crystal-type filter sampled every 100 Hz behaves like the block it was
    sampled from: same level across the band, same build-up in time."""
    bpf = netlist(source("V1", "A", "10M", 0),
                  element("X1", "bpf", [("in", "A"), ("out", "B")], f0="10M", bw="4k", order=3), directives=QUIET)
    ref = rfsim.run_netlist(bpf)
    f = np.arange(10e6 - 60e3, 10e6 + 60e3, 100.0)
    file = write_s2p(tmp_path / "xtal.s2p", f, ref.graph.blocks["X1"].response(f))
    res = rfsim.run_netlist(two_port(file))
    err = res.nets["B"].comps[10e6] - ref.nets["B"].comps[10e6]
    assert np.max(np.abs(err)) < 2e-3 * np.max(np.abs(ref.nets["B"].comps[10e6]))
    framed = rfsim.run_netlist(two_port(file), frame=177)
    np.testing.assert_allclose(framed.nets["B"].comps[10e6], res.nets["B"].comps[10e6], atol=1e-9)


def test_flat_response_with_fine_data_does_not_ring(tmp_path):
    """A 3.4-sample delay with 1 kHz data goes through the FIR; the envelope stays flat."""
    f = np.arange(9.9e6, 10.1e6, 1e3)
    file = write_s2p(tmp_path / "flat.s2p", f, 0.5 * np.exp(-2j * np.pi * f * 34e-6))
    res = rfsim.run_netlist(two_port(file))
    env = np.abs(res.nets["B"].comps[10e6] / res.nets["A"].comps[10e6][0])
    assert np.max(np.abs(env[10:] - 0.5)) < 1e-3 and np.all(env[:2] < 1e-3)


def test_passive_noise_floor_and_active_noise_figure(tmp_path):
    on = ".sim fs=100k tstop=1 noise=1"
    pad = write_s2p(tmp_path / "pad.s2p", [1e6, 1e9], 0.1)
    n = lambda res: np.var(res.nets["B"].comps[10e6] - np.mean(res.nets["B"].comps[10e6])) / 100  # noqa: E731
    ktb = 1.380649e-23 * 290 * 100e3
    res = rfsim.run_netlist(two_port(pad, power=-100, directives=on))
    assert 10 * np.log10(n(res) / ktb) == pytest.approx(0, abs=0.1)  # a pad never gets below kT0
    assert cascade(rfsim.run_netlist(two_port(pad)))[-1].nf_db == pytest.approx(20, abs=0.01)
    # Fmin 1 dB, gamma_opt 0.5, rn 0.2: F(50 ohm) = 1.2589 + 4(0.2)(0.25)/2.25 = 1.3478 = 1.296 dB
    lna = write_s2p(tmp_path / "lna.s2p", [1e6, 1e9], 10, s12=0, tail="1e6 1 .5 0 .2\n1e9 1 .5 0 .2")
    res = rfsim.run_netlist(two_port(lna, power=-100, directives=on))
    assert res.graph.blocks["X1"].nf_db(10e6) == pytest.approx(1.296, abs=0.001)
    assert 10 * np.log10(n(res) / ktb) == pytest.approx(20 + 1.296, abs=0.1)
    res = rfsim.run_netlist(two_port(lna, nf=6))
    assert cascade(res)[-1].nf_db == 6
    bare = write_s2p(tmp_path / "bare.s2p", [1e6, 1e9], 10, s12=0)
    assert any("no noise data" in w for w in rfsim.run_netlist(two_port(bare, directives=on)).warnings)


def test_three_port_splitter_and_combiner_follow_the_wiring(tmp_path):
    k = 1 / np.sqrt(2)
    p = tmp_path / "w.s3p"
    row = f"0 0 {k} 0 {k} 0\n {k} 0 0 0 0 0\n {k} 0 0 0 0 0"
    p.write_text(f"# MHz S RI R 50\n1 {row}\n1000 {row}\n")
    pins = lambda a, b, c: [("1", a), ("2", b), ("3", c), ("gnd", "0")]  # noqa: E731
    nl = netlist(source("V1", "A", "10M", 0), element("X1", "sparam3", pins("A", "B", "C"), file=p),
                 element("X2", "sparam3", pins("D", "B", "C"), file=p), directives=QUIET)  # reversed: a combiner
    res = rfsim.run_netlist(nl)
    assert res.graph.blocks["X1"].in_ports == [1] and res.graph.blocks["X2"].in_ports == [2, 3]
    assert res.tone_dbm("B", 10e6) == pytest.approx(-3.01, abs=0.01)
    assert res.tone_dbm("D", 10e6) == pytest.approx(0, abs=0.01)


def test_one_port_is_a_load_and_errors_are_clear(tmp_path):
    p = tmp_path / "ant.s1p"
    p.write_text("# MHz S MA\n1 .2 10\n100 .2 10\n")
    nl = netlist(source("V1", "A", "10M", 0), element("X1", "sparam1", [("1", "A"), ("gnd", "0")], file=p),
                 directives=QUIET)
    assert rfsim.run_netlist(nl).tone_dbm("A", 10e6) == pytest.approx(0, abs=0.01)
    with pytest.raises(FileNotFoundError, match="X1"):
        rfsim.run_netlist(two_port("missing.s2p"))
    with pytest.raises(ValueError, match="1 ports, the symbol has 2"):
        rfsim.run_netlist(two_port(p))
    f = write_s2p(tmp_path / "n.s2p", [20e6, 30e6], 0.5)
    assert any("covers 20 to 30 MHz" in w for w in rfsim.run_netlist(two_port(f)).warnings)
