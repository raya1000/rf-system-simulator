"""Digital modulation: data, mapping, shaping, receiver and channel, checked against theory."""

import math

import numpy as np
import pytest
from helpers import element, netlist, source

from rfsim import run, run_netlist
from rfsim import digital as dg
from rfsim.budget import cascade
from rfsim.sweep import ber_curve, parse_values

LINEAR = ["bpsk", "qpsk", "8psk", "16qam", "64qam", "ook"]
FSK = ["2fsk", "4fsk", "msk", "gmsk", "gfsk"]


def link(scheme, fs="9.6k", tstop=2, chan=None, mod=None, demod=None, rs=1200):
    mod = {"scheme": scheme, "fc": "10M", "power": -10, "symbol_rate": rs, **(mod or {})}
    return netlist(
        element("U1", "dig_mod", [("out", "TX")], **mod),
        element("X1", "channel", [("in", "TX"), ("out", "RX")], **(chan or {})),
        element("U2", "dig_demod", [("in", "RX"), ("out", "DATA")], **(demod or {})),
        directives=f".sim fs={fs} tstop={tstop} noise=0")


@pytest.mark.parametrize("order", [7, 9, 15])
def test_prbs_period_and_balance(order):
    n = (1 << order) - 1
    bits = dg.data_bits(f"prbs{order}", 2 * n)
    assert np.array_equal(bits[:n], bits[n:])
    assert bits[:n].sum() == (n + 1) // 2  # one more 1 than 0 per period
    assert not np.array_equal(bits[: n // 2], bits[1: n // 2 + 1])


@pytest.mark.parametrize("name", ["qpsk", "8psk", "16qam", "64qam"])
def test_gray_neighbours_differ_by_one_bit(name):
    sch = dg.scheme(name)
    pts = sch.points
    dmin = min(abs(a - b) for i, a in enumerate(pts) for b in pts[i + 1:])
    for i, a in enumerate(pts):
        for j, b in enumerate(pts):
            if i != j and abs(a - b) < dmin * 1.01:
                assert bin(i ^ j).count("1") == 1
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0)


@pytest.mark.parametrize("name", LINEAR + FSK)
def test_average_power_and_clean_loopback(name):
    res = run_netlist(link(name, chan={"freq_offset": 7.3, "phase": 33}))
    tx = res.nets["TX"].comps[10e6][2000:]
    p = 10 * np.log10(np.mean(np.abs(tx) ** 2) / 100) + 30
    # OOK power depends on how the data's ones cluster over a short record
    assert p == pytest.approx(-10, abs=0.4 if name == "ook" else 0.15)
    m = res.measurements["U2"]
    assert m.ok and m.errors == 0 and m.bits > 2000
    assert m.freq_offset_hz == pytest.approx(7.3, abs=0.2)
    if name in LINEAR:
        assert m.evm_pct < 0.5


@pytest.mark.parametrize("name,ebn0", [("bpsk", 4), ("qpsk", 4), ("8psk", 8), ("16qam", 8),
                                       ("64qam", 12), ("ook", 8), ("2fsk", 8), ("4fsk", 6)])
def test_ber_matches_theory(name, ebn0):
    k = dg.scheme(name).bits
    res = run_netlist(link(name, fs="8k", tstop=40, rs=1000, chan={"ebn0": ebn0, "bit_rate": 1000 * k}))
    m = res.measurements["U2"]
    theory = float(dg.ber_theory(name, ebn0))
    assert m.errors > 100
    assert m.ber == pytest.approx(theory, rel=0.15)


def test_mer_equals_es_over_n0():
    # QPSK at Eb/N0 = 15 dB: Es/N0 = 18 dB, which an ideal matched-filter receiver reports as MER
    res = run_netlist(link("qpsk", tstop=10, chan={"ebn0": 15, "bit_rate": 2400}))
    assert res.measurements["U2"].mer_db == pytest.approx(18.0, abs=0.4)


def test_rrc_spectrum_is_band_limited():
    res = run_netlist(link("qpsk", fs="19.2k", tstop=4, mod={"alpha": 0.25}))
    x = res.nets["TX"].comps[10e6]
    f = np.fft.fftfreq(len(x), 1 / 19.2e3)
    psd = np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2
    outside = psd[np.abs(f) > (1 + 0.25) * 1200 / 2 + 20].sum() / psd.sum()
    assert outside < 1e-3


def test_demod_copies_scheme_from_modulator():
    res = run_netlist(link("16qam", mod={"symbol_rate": 2000, "alpha": 0.5, "data": "prbs9"}))
    m = res.measurements["U2"]
    assert m.scheme == "16qam" and m.symbol_rate == 2000 and m.errors == 0


def test_frames_reproduce_single_run():
    a = run("examples/qpsk_link.json", noise=False)
    b = run("examples/qpsk_link.json", noise=False, frame=7000)
    for net, sig in a.nets.items():
        for k, x in sig.comps.items():
            assert np.allclose(b.nets[net].comps[k], x, atol=1e-5)
    assert a.measurements["U2"].errors == b.measurements["U2"].errors == 0
    assert b.measurements["U2"].evm_pct == pytest.approx(a.measurements["U2"].evm_pct, rel=1e-3)


def _cw_channel(**chan):
    nl = netlist(source("V1", "IN", "10M", 0),
                 element("X1", "channel", [("in", "IN"), ("out", "OUT")], **chan),
                 directives=".sim fs=10k tstop=50 noise=0")
    return run_netlist(nl).nets["OUT"].comps[10e6]


def test_rayleigh_fading_statistics():
    h = _cw_channel(fading="rayleigh", doppler=20)
    g = np.abs(h) ** 2 / (2 * 50 * 1e-3)  # power gain relative to the 0 dBm input
    assert np.mean(g) == pytest.approx(1.0, abs=0.15)
    assert np.mean(g < 0.1) == pytest.approx(1 - math.exp(-0.1), abs=0.03)  # Rayleigh: P(g < x) = 1 - e^-x


def test_static_multipath_adds_paths_with_carrier_phase():
    # second path 1 ms later at -6 dB: at 10 MHz the carrier phase turns 10^4 whole cycles, so the paths add
    y = _cw_channel(paths="0:0, 1m:-6", loss=3)
    p = 10 * np.log10(np.mean(np.abs(y[100:]) ** 2) / 100) + 30
    assert p == pytest.approx(20 * np.log10(1.5) - 3, abs=0.01)


def test_channel_budget_and_loss_noise():
    res = run("examples/qpsk_link.json")
    stage = {s.refdes: s for s in cascade(res)}["X1"]
    assert stage.gain_db == pytest.approx(-124.0) and stage.nf_db == pytest.approx(124.0)
    # the receiver's measured MER follows the budget's SNR in the symbol bandwidth
    snr_es = cascade(res)[-1].snr_db_hz - 10 * np.log10(2400)
    assert res.measurements["U2"].mer_db == pytest.approx(snr_es, abs=0.6)


def test_ber_sweep_helpers():
    assert parse_values("0:2:6") == [0, 2, 4, 6]
    assert parse_values("1,3") == [1, 3]
    scheme, pts = ber_curve("examples/qpsk_ber.json", "X1.ebn0", [2, 6], tstop=10)
    assert scheme == "qpsk" and [p.value for p in pts] == [2, 6]
    assert pts[0].ber > pts[1].ber and pts[0].theory == pytest.approx(float(dg.ber_theory("qpsk", 2)))
