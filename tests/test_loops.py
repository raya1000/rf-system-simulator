"""PLL and AGC blocks against textbook loop theory."""

import math

import numpy as np
import pytest
from helpers import element, netlist, source

import rfsim
from rfsim.blocks.loops import PhaseLockedLoop
from rfsim.signal import Signal
from rfsim.sweep import run_sweep
from rfsim.units import dbm_to_watts

QUIET = ".sim fs=100k tstop=200m noise=0"


def pll(net_in="IN", ref="U1", **props):
    return element(ref, "pll", [("in", net_in), ("out", "VCO"), ("ctrl", "CTRL")], **props)


def agc(net_in="IN", ref="U1", **props):
    return element(ref, "agc", [("in", net_in), ("out", "OUT"), ("ctrl", "CTRL")], **props)


def vco_phase(res, f, net="VCO"):
    """VCO phase relative to a carrier at exactly ``f``, rad."""
    sig = res.nets[net]
    k = sig.key_for(f)
    return np.unwrap(np.angle(sig.comps[k] * np.exp(2j * np.pi * (k - f) * sig.t)))


def drive(x, fs=100e3, frames=1, **props):
    """Run a bare PLL on the input envelope ``x`` at 10 MHz; returns the VCO phase."""
    nl = netlist(source("V1", "IN", "10M", 0), pll(fc="10M", **props),
                 directives=f".sim fs={fs} tstop={len(x) / fs} noise=0")
    blk = PhaseLockedLoop(nl.elements[1], rfsim.engine.settings_from(nl))
    out, t0 = [], 0.0
    for part in np.array_split(x, frames):
        sig = Signal(fs, len(part), 50.0, t0)
        sig.add(10e6, part)
        blk.begin_frame(t0, len(part))
        out.append(blk.process({"in": sig})["out"].comps[10e6 * blk.ratio_n / blk.ratio_r])
        t0 += len(part) / fs
    return np.unwrap(np.angle(np.concatenate(out))), blk


@pytest.mark.parametrize("zeta", [0.5, 0.707])
@pytest.mark.parametrize("detector", ["pfd", "mixer"])
def test_phase_step_response(zeta, detector):
    fs, bw, step = 100e3, 200.0, 0.1
    x = np.ones(6000, dtype=complex)
    x[1000:] *= np.exp(1j * step)
    th, _ = drive(x, fs, bw=bw, damping=zeta, detector=detector)
    t = np.arange(5000) / fs
    wn = 2 * bw / (zeta + 1 / (4 * zeta))
    wd = wn * math.sqrt(1 - zeta**2)
    e = step * np.exp(-zeta * wn * t) * (np.cos(wd * t) - zeta / math.sqrt(1 - zeta**2) * np.sin(wd * t))
    assert np.max(np.abs((step - th[1000:]) - e)) < 0.02 * step


def test_tracks_a_frequency_offset_with_no_phase_error():
    nl = netlist(source("V1", "IN", 10.002e6, -60), pll(fc="10M", bw=200, kvco=500), directives=QUIET)
    res = rfsim.run_netlist(nl)
    err = vco_phase(res, 10.002e6)[-5000:]
    assert np.ptp(err) < 1e-6 and abs(math.remainder(err[-1], 2 * math.pi)) < 1e-6
    assert res.nets["CTRL"].comps[0.0][-1].real == pytest.approx(2000 / 500, rel=1e-6)
    st = res.loops["U1"].values
    assert st["pull"] == pytest.approx(2000, abs=0.01) and st["phase_error"] < 0.01
    assert "locked at" in res.report()


def test_mixer_detector_needs_a_small_offset():
    def lock(**p):
        return rfsim.run_netlist(netlist(source("V1", "IN", 10.002e6, 0), pll(fc="10M", bw=100, **p),
                                         directives=QUIET))
    far = lock(detector="mixer")  # 2 kHz away: pull-in, about dw^2 / (2 zeta wn^3), takes 16 s
    assert math.isnan(far.loops["U1"].values["lock"])
    assert any("not locked" in w for w in far.warnings)
    assert lock(detector="pfd").loops["U1"].values["lock"] < 0.2
    held = lock(detector="pfd", range=500)
    assert math.isnan(held.loops["U1"].values["lock"])
    assert held.loops["U1"].values["pull"] == pytest.approx(500)


def test_synthesizer_ratio():
    nl = netlist(source("V1", "IN", 10.00001e6, 0), pll(fc="10M", n=893, r=100, bw=500, power=7), directives=QUIET)
    res = rfsim.run_netlist(nl)
    f = 10.00001e6 * 8.93
    ph = vco_phase(res, f)[-5000:]
    assert np.ptp(ph) < 1e-5
    assert res.tone_dbm("VCO", f, start=0.1) == pytest.approx(7, abs=0.01)
    assert res.loops["U1"].values["pull"] == pytest.approx(10 * 8.93, abs=0.01)


def test_phase_noise_from_thermal_noise():
    # variance = N0 B / P for the VCO phase of a locked loop
    nl = netlist(source("V1", "IN", "10M", -130), pll(fc="10M", bw=100, detector="mixer"),
                 directives=".sim fs=20k tstop=20 noise=1 seed=3")
    ph = vco_phase(rfsim.run_netlist(nl), 10e6)[20000:]
    theory = 1.380649e-23 * 290 * 100 / dbm_to_watts(-130)
    assert np.var(ph) == pytest.approx(theory, rel=0.12)


def test_vco_phase_noise_is_cleaned_inside_the_loop():
    # free-running random walk with intensity q leaves q / (4 zeta wn) after a type 2 loop
    bw, zeta = 100.0, 0.707
    nl = netlist(source("V1", "IN", "10M", 0), pll(fc="10M", bw=bw, pn=-70, pn_offset=1e3),
                 directives=".sim fs=20k tstop=20 noise=1 seed=5")
    ph = vco_phase(rfsim.run_netlist(nl), 10e6)[20000:]
    q = 4 * math.pi**2 * 1e-7 * 1e6
    wn = 2 * bw / (zeta + 1 / (4 * zeta))
    assert np.var(ph) == pytest.approx(q / (4 * zeta * wn), rel=0.12)


def test_fm_demodulation_from_the_control_voltage():
    nl = netlist(element("V1", "vsin", [("+", "MSG"), ("-", "0")], freq=1000, amplitude=1),
                 element("X1", "fm_mod", [("in", "MSG"), ("out", "IN")], fc="10M", power=-20, deviation="3k"),
                 pll(fc="10M", bw="10k", kvco="3k"), directives=".sim fs=400k tstop=50m noise=0")
    c = rfsim.run_netlist(nl).nets["CTRL"].comps[0.0].real[-8000:]
    t = np.arange(8000) / 400e3
    level = 2 * abs(np.mean(c * np.exp(-2j * np.pi * 1000 * t)))
    # closed-loop transfer H at 1 kHz
    zeta = 0.707
    wn, w = 2 * 10e3 / (zeta + 1 / (4 * zeta)), 2 * math.pi * 1000
    h = (2j * zeta * wn * w + wn**2) / (wn**2 - w**2 + 2j * zeta * wn * w)
    assert level == pytest.approx(abs(h), rel=0.02)


@pytest.mark.parametrize("scheme,detector,order", [("bpsk", "bpsk", 2), ("qpsk", "qpsk", 4)])
def test_costas_recovers_a_suppressed_carrier(scheme, detector, order):
    nl = netlist(element("X1", "dig_mod", [("data", "0"), ("out", "IN")], fc="10M", power=-20, scheme=scheme,
                         rate="2k"),
                 element("X2", "channel", [("in", "IN"), ("out", "RX")], freq_offset=15),
                 pll("RX", fc="10M", bw=30, detector=detector), directives=".sim fs=50k tstop=1 noise=0")
    res = rfsim.run_netlist(nl)
    st = res.loops["U1"].values
    assert st["lock"] < 0.5 and st["pull"] == pytest.approx(15, abs=1.0)
    ph = vco_phase(res, 10e6 + 15)[-20000:]
    grid = math.pi if order == 2 else math.pi / 2
    rel = (ph - np.round(ph.mean() / grid) * grid)
    assert abs(rel.mean()) < 0.1 and rel.std() < 0.1


def test_pll_drives_a_mixer():
    # carrier recovery: the VCO is the LO, so the carrier lands at 0 Hz
    nl = netlist(source("V1", "IN", 10.0005e6, -10), pll(fc="10M", bw=200),
                 element("X1", "mixer", [("in", "IN"), ("lo", "VCO"), ("out", "IF")], gain=0, plo=7),
                 directives=QUIET)
    res = rfsim.run_netlist(nl)
    y = res.nets["IF"].comps[0.0][-1000:]
    assert np.ptp(y.real) < 1e-6 * abs(y[0]) and abs(y[0].real) > 0.09


@pytest.mark.parametrize("detector", ["pfd", "mixer", "bpsk", "qpsk"])
def test_pll_frames_match_one_run(detector):
    rng = np.random.default_rng(1)
    n = 8000
    x = np.exp(2j * np.pi * 30 * np.arange(n) / 100e3) + 0.1 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    if detector == "bpsk":
        x *= np.repeat(rng.choice([-1, 1], n // 50), 50)
    a, b1 = drive(x, bw=300, detector=detector)
    b, b7 = drive(x, bw=300, detector=detector, frames=7)
    assert np.allclose(a, b, atol=1e-9)
    assert b1.loop_status.values["phase_error"] == pytest.approx(b7.loop_status.values["phase_error"], rel=1e-6)


def test_divided_reference_frames_match_one_run():
    x = np.exp(2j * np.pi * 400 * np.arange(8000) / 100e3)
    _, b1 = drive(x, bw=300, n=7, r=5)
    _, b7 = drive(x, bw=300, n=7, r=5, frames=7)
    assert b1.loop_status.values == pytest.approx(b7.loop_status.values, rel=1e-6, abs=1e-9)
    assert b1.loop_status.values["phase_error"] < 0.1


@pytest.mark.parametrize("props,match", [({"detector": "xor"}, "detector"), ({"n": 0}, "positive"),
                                         ({"detector": "bpsk", "r": 2}, "r = 1"), ({"bw": 0}, "positive")])
def test_bad_pll_values(props, match):
    with pytest.raises(ValueError, match=match):
        rfsim.run_netlist(netlist(source("V1", "IN", "10M", 0), pll(**props), directives=QUIET))


def test_pll_needs_envelope_mode():
    with pytest.raises(ValueError, match="envelope"):
        rfsim.run_netlist(netlist(source("V1", "IN", "10k", 0), pll(), directives=QUIET + " mode=passband"))


# -- AGC ----------------------------------------------------------------------

@pytest.mark.parametrize("level_in", [-60, -40, -15])
def test_agc_holds_its_level(level_in):
    nl = netlist(source("V1", "IN", "10M", level_in), agc(level=-10, attack="1m", decay="5m"), directives=QUIET)
    res = rfsim.run_netlist(nl)
    assert res.tone_dbm("OUT", 10e6, start=0.1) == pytest.approx(-10, abs=0.01)
    assert res.nets["CTRL"].comps[0.0][-1].real == pytest.approx((-10 - level_in) * 0.1, abs=1e-3)


def test_agc_gain_limits_are_reported():
    def run(p):
        return rfsim.run_netlist(netlist(source("V1", "IN", "10M", p), agc(max_gain=40, min_gain=0, decay="5m"),
                                         directives=QUIET + " settle=100m")).loops["U1"]
    assert run(-80).values["agc_gain"] == pytest.approx(40) and "too weak" in run(-80).text
    assert run(10).values["agc_gain"] == pytest.approx(0) and "too strong" in run(10).text


def gain_after_step(p_hi, p_lo, n_hi=20000, n=60000, fs=100e3, frames=1, **props):
    """AGC gain in dB for an input that drops from p_hi to p_lo dBm at sample n_hi."""
    from rfsim.blocks.loops import AutomaticGainControl
    from rfsim.units import dbm_to_vpeak
    nl = netlist(source("V1", "IN", "10M", 0), agc(**props), directives=f".sim fs={fs} tstop={n / fs} noise=0")
    blk = AutomaticGainControl(nl.elements[1], rfsim.engine.settings_from(nl))
    x = np.full(n, dbm_to_vpeak(p_hi, 50), dtype=complex)
    x[n_hi:] = dbm_to_vpeak(p_lo, 50)
    out, t0 = [], 0.0
    for part in np.array_split(x, frames):
        sig = Signal(fs, len(part), 50.0, t0)
        sig.add(10e6, part)
        blk.begin_frame(t0, len(part))
        out.append(blk.process({"in": sig})["ctrl"].comps[0.0].real / blk.num("slope"))
        t0 += len(part) / fs
    return np.concatenate(out)


def test_agc_decay_rate_and_hang():
    # far below the target the gain rises at 4.34 / decay dB per second, after the hang time
    g = gain_after_step(-20, -60, level=-10, decay="50m", hang="100m", attack="1m")
    assert np.ptp(g[20000:29900]) < 0.02
    slope = (g[36000] - g[32000]) / 0.04
    assert slope == pytest.approx(4.343 / 0.05, rel=0.02)


def test_agc_settles_with_its_time_constant():
    # near the target the output error decays as exp(-t / tau)
    g = gain_after_step(-20, -20.2, level=-10, decay="20m", attack="1m")
    err = g[-1] - g[20000:]
    assert err[2000] / err[0] == pytest.approx(math.exp(-1), rel=0.05)


def test_agc_overload_is_caught_without_undershoot():
    g = gain_after_step(-60, 0, level=-10, attack="1m", decay="50m")
    assert g[20010] == pytest.approx(-10, abs=0.5) or g[21000] == pytest.approx(-10, abs=0.5)
    assert g[20000:].min() > -10.01


def test_agc_frames_match_one_run():
    p = dict(level=-10, decay="20m", hang="10m")
    assert np.allclose(gain_after_step(-20, -50, **p), gain_after_step(-20, -50, frames=9, **p))


def test_agc_noise_figure_and_passband():
    nl = netlist(source("V1", "IN", "10k", -40), agc(level=-10), directives=".sim fs=1M tstop=100m noise=0 mode=passband")
    assert rfsim.run_netlist(nl).tone_dbm("OUT", 10e3, start=0.05) == pytest.approx(-10, abs=0.05)
    from rfsim.budget import cascade
    nl = netlist(source("V1", "IN", "10M", -40), agc(level=-10, nf=9), directives=".sim fs=100k tstop=100m settle=50m")
    rows = cascade(rfsim.run_netlist(nl))
    assert rows[-1].cum_nf_db == pytest.approx(9, abs=0.05)
    assert rows[-1].cum_gain_db == pytest.approx(30, abs=0.1)


def test_control_nets_do_not_end_the_signal_path():
    nl = netlist(source("V1", "IN", "10M", -40), agc(), directives=QUIET)
    assert rfsim.run_netlist(nl).graph.output_nets() == ["CTRL", "OUT"]


def test_loop_measures_in_a_sweep():
    nl = netlist(source("V1", "IN", "10M", 0), pll(fc="9.999M"), directives=QUIET)
    sw = run_sweep(nl, {"U1.bw": [100, 400]}, ["lock", "phase_error(U1)", "pull"])
    lock = sw.column("lock")
    assert lock[1] < lock[0] < 0.2
    assert sw.column("pull") == pytest.approx([1000, 1000], abs=0.1)
    with pytest.raises(ValueError, match="AGC"):
        run_sweep(nl, {"U1.bw": [100]}, ["agc_gain"])


def test_budget_stops_at_a_pll():
    from rfsim.budget import cascade
    nl = netlist(source("V1", "IN", "10M", -40), element("A1", "rf_amp", [("in", "IN"), ("out", "B")], gain=20, nf=3),
                 pll("B"), directives=QUIET)
    assert [r.refdes for r in cascade(rfsim.run_netlist(nl))] == ["V1", "A1"]
