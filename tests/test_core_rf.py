"""Core RF phase: carrier merging, intermodulation, LO spurs, frames, filter noise."""

import math

import numpy as np
import pytest

from helpers import element, netlist, source
from rfsim import run_netlist
from rfsim.budget import cascade
from rfsim.signal import Signal
from rfsim.units import KT0

FS = "100k"


def two_tone_amp(f1, f2, p_in=-30, tstop="10m", **amp):
    amp = {"gain": 20, "nf": 3, "oip3": 25, **amp}
    return netlist(
        source("V1", "a", f1, p_in),
        source("V2", "b", f2, p_in),
        element("C1", "combiner", [("in1", "a"), ("in2", "b"), ("out", "c")]),
        element("A1", "rf_amp", [("in", "c"), ("out", "d")], **amp),
        directives=f".sim fs={FS} tstop={tstop} noise=0",
    )


def test_close_carriers_share_one_envelope():
    s = Signal(100e3, 1000)
    s.add(10e6, 1.0)
    s.add(10.001e6, 1.0)
    assert list(s.comps) == [10e6]
    # two equal tones: total power is twice one tone
    assert s.power_dbm(10e6) == pytest.approx(10 * math.log10(2 * 1 / 100) + 30, abs=0.01)


def test_in_band_two_tone_im3():
    # tones 1 kHz apart share an envelope; IM3 = 3 Pin - 2 IIP3 + G
    res = run_netlist(two_tone_amp("10M", "10.001M", tstop="100m"))  # 10 Hz bins keep window leakage away
    iip3 = 25 - 20
    expected = 3 * -30 - 2 * iip3 + 20
    assert res.tone_dbm("d", 9.999e6) == pytest.approx(expected, abs=0.05)
    assert res.tone_dbm("d", 10.002e6) == pytest.approx(expected, abs=0.05)
    assert res.tone_dbm("d", 10e6) == pytest.approx(-10, abs=0.05)


def test_wide_two_tone_im3_and_harmonics():
    # tones 1 MHz apart are separate carriers; products come from the polynomial expansion
    res = run_netlist(two_tone_amp("10M", "11M"))
    out = res.signal("d")
    im3 = 3 * -30 - 2 * 5 + 20
    for f in (9e6, 12e6, 31e6, 32e6):  # 2f1-f2, 2f2-f1, 2f1+f2, 2f2+f1
        assert out.power_dbm(f) == pytest.approx(im3, abs=0.02), f
    # third harmonic of one tone sits 9.54 dB below an IM3 product at the same drive
    assert out.power_dbm(30e6) == pytest.approx(im3 - 20 * math.log10(3), abs=0.02)
    # no even-order products without an IP2
    assert out.power_dbm(1e6) == -math.inf


def test_second_order_products_from_oip2():
    res = run_netlist(two_tone_amp("10M", "11M", oip2=45))
    out = res.signal("d")
    iip2 = 45 - 20
    im2 = 2 * -30 - iip2 + 20
    assert out.power_dbm(1e6) == pytest.approx(im2, abs=0.02)  # f2 - f1
    assert out.power_dbm(21e6) == pytest.approx(im2, abs=0.02)  # f1 + f2
    assert out.power_dbm(20e6) == pytest.approx(im2 - 6.02, abs=0.02)  # 2 f1


def test_amplifier_saturates_instead_of_folding_back():
    nl = netlist(source("V1", "a", "10M", 25),
                 element("A1", "rf_amp", [("in", "a"), ("out", "b")], gain=20, oip3=25),
                 directives=".sim fs=100k tstop=1m noise=0")
    res = run_netlist(nl)
    iip3 = 5
    p_sat_in = iip3 - 10 * math.log10(3)
    expected = p_sat_in + 20 + 20 * math.log10(2 / 3)
    assert res.signal("b").power_dbm(10e6) == pytest.approx(expected, abs=0.01)


def test_mixer_lo_harmonic_spurs():
    nl = netlist(source("V1", "rf", "100M", -30), source("V2", "lo", "90M", 10),
                 element("MX1", "mixer", [("RF", "rf"), ("LO", "lo"), ("IF", "if")], gain=-6, lo_order=3),
                 directives=".sim fs=100k tstop=1m noise=0")
    out = run_netlist(nl).signal("if")
    assert out.power_dbm(10e6) == pytest.approx(-36, abs=0.01)
    assert out.power_dbm(190e6) == pytest.approx(-36, abs=0.01)
    spur = -36 - 20 * math.log10(3)
    assert out.power_dbm(170e6) == pytest.approx(spur, abs=0.01)  # 3 LO - RF
    assert out.power_dbm(370e6) == pytest.approx(spur, abs=0.01)  # 3 LO + RF


def narrow_bpf(frame=0):
    return netlist(source("V1", "a", "10M", 0),
                   element("X1", "bpf", [("in", "a"), ("out", "b")], f0="10M", bw=100, order=2),
                   directives=f".sim fs=10k tstop=1 noise=0 frame={frame}")


def test_narrow_filter_settles_and_matches_across_frames():
    whole = run_netlist(narrow_bpf())
    framed = run_netlist(narrow_bpf(frame=1000))
    y_whole = whole.signal("b").comps[10e6]
    y_framed = framed.signal("b").comps[10e6]
    assert np.max(np.abs(y_whole - y_framed)) < 1e-9
    # causal start-up: the output builds up from zero
    final = np.abs(y_whole[-1])
    assert np.abs(y_whole[0]) < 0.1 * final
    # steady state after settling is the centre gain, 0 dB
    tail = y_whole[len(y_whole) // 2:]
    assert 10 * math.log10(np.mean(np.abs(tail) ** 2) / 100) + 30 == pytest.approx(0.0, abs=0.01)


def test_frames_match_whole_record_for_sample_chain():
    from pathlib import Path

    from rfsim import run

    ex = Path(__file__).parent.parent / "examples" / "simple_rx.json"
    a = run(ex, noise=False)
    b = run(ex, noise=False, frame=128)
    for net, sig in a.nets.items():
        for fc, x in sig.comps.items():
            assert np.max(np.abs(x - b.nets[net].comps[fc])) < 1e-12 + 1e-9 * np.max(np.abs(x)), (net, fc)


def test_filter_loss_noise_keeps_kt0_floor():
    nl = netlist(source("V1", "a", "50M", 0),
                 element("X1", "lpf", [("in", "a"), ("out", "b")], f0="1M", order=5),
                 directives=".sim fs=100k tstop=100m noise=1 seed=2")
    res = run_netlist(nl)
    kt0b = 10 * math.log10(KT0 * 100e3) + 30
    # the 50 MHz tone is gone (5th order at 50x cutoff); what is left is kT0 B
    assert res.signal("b").power_dbm(50e6) == pytest.approx(kt0b, abs=0.2)


def test_budget_noise_columns():
    from pathlib import Path

    from rfsim import run

    res = run(Path(__file__).parent.parent / "examples" / "simple_rx.json", noise=False)
    last = cascade(res)[-1]
    kt0 = 10 * math.log10(KT0) + 30
    assert last.noise_dbm_hz == pytest.approx(kt0 + last.cum_nf_db + last.cum_gain_db)
    assert last.snr_db_hz == pytest.approx(last.p_out_dbm - last.noise_dbm_hz)
