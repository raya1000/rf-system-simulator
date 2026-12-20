import math
from pathlib import Path

import numpy as np
import pytest

import rfsim
from rfsim.blocks import Settings
from rfsim.blocks.filters import BandPass, LowPass
from rfsim.blocks.rf import cubic_compression
from rfsim.budget import cascade
from rfsim.netlist import Element, Pin
from rfsim.units import dbm_to_vpeak, parse_value, vpeak_to_dbm

EXAMPLE = Path(__file__).parent.parent / "examples" / "simple_rx.json"


@pytest.mark.parametrize("text,value", [
    ("100M", 100e6), ("100Meg", 100e6), ("1G", 1e9), ("10k", 10e3), ("3m", 3e-3),
    ("-6", -6.0), ("100MHz", 100e6), ("2.5u", 2.5e-6), ("1e3", 1e3), ("0.5", 0.5),
])
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value)


def test_dbm_volts_round_trip():
    assert dbm_to_vpeak(10.0) == pytest.approx(1.0, rel=1e-3)
    assert vpeak_to_dbm(1.0) == pytest.approx(10.0, abs=0.01)


def _filter(cls, **props):
    el = Element("X", cls.type_name, [Pin(1, "in", "a"), Pin(2, "out", "b")],
                 {k: str(v) for k, v in props.items()})
    return cls(el, Settings())


def test_butterworth_lpf_is_3db_at_cutoff():
    f = _filter(LowPass, f0="10M", order=3, type="Butterworth")
    assert f.gain_db(10e6) == pytest.approx(-3.01, abs=0.01)
    # 3rd order: 10*log10(1 + 9**6) at 9x cutoff
    assert f.gain_db(90e6) == pytest.approx(-10 * math.log10(1 + 9**6), abs=0.01)


def test_bpf_centre_and_edges():
    f = _filter(BandPass, f0="100M", bw="100M", order=3, type="Butterworth")
    lo, hi = f.edges_hz()
    assert hi - lo == pytest.approx(100e6)
    assert math.sqrt(lo * hi) == pytest.approx(100e6)
    assert f.gain_db(100e6) == pytest.approx(0.0, abs=0.01)
    assert f.gain_db(lo) == pytest.approx(-3.01, abs=0.01)


def test_cubic_compression_p1db_is_9p6_db_below_iip3():
    iip3 = 15.0
    p_in = iip3 - 9.64
    x = np.full(4, dbm_to_vpeak(p_in), dtype=complex)
    y = cubic_compression(x, iip3, 50.0)
    assert vpeak_to_dbm(abs(y[0])) - p_in == pytest.approx(-1.0, abs=0.02)


def test_example_order_and_levels():
    res = rfsim.run(EXAMPLE, noise=False)
    order = res.graph.order
    assert order.index("V2") < order.index("AT1") < order.index("X1") < order.index("MX1")
    assert order.index("V1") < order.index("MX1") < order.index("X2") < order.index("A1")
    out = res.signal("N006")
    # 10 dBm - 70 dB - 6 dB conversion - 3.01 dB (LPF at cutoff) + 20 dB
    assert out.power_dbm(10e6) == pytest.approx(-49.01, abs=0.02)
    # LO leakage: 10 dBm - 35 dB - LPF at 90 MHz + 20 dB
    lo_leak = 10 - 35 - 10 * math.log10(1 + 9**6) + 20
    assert out.power_dbm(90e6) == pytest.approx(lo_leak, abs=0.02)
    # mixer makes both sidebands at equal level before the LPF
    if_net = res.signal("N004")
    assert if_net.power_dbm(190e6) == pytest.approx(-66.0, abs=0.01)
    assert if_net.power_dbm(10e6) == pytest.approx(-66.0, abs=0.01)


def test_noise_floor_matches_kt0b():
    res = rfsim.run(EXAMPLE, noise=True, seed=3, tstop=0.1)  # 10k samples
    # 190 MHz carries only noise at the amp output. The LPF's own loss leaves kT0 at
    # its output, so the amp sees F*kT0*B: kT0B + NF (3 dB) + gain (20 dB).
    kt0b = 10 * math.log10(1.380649e-23 * 290 * res.settings.fs) + 30
    expected = kt0b + 3 + 20
    assert res.signal("N006").power_dbm(190e6) == pytest.approx(expected, abs=0.3)


def test_cascade_budget_follows_friis():
    res = rfsim.run(EXAMPLE, noise=False)
    stages = cascade(res)
    assert [s.refdes for s in stages] == ["V2", "AT1", "X1", "MX1", "X2", "A1"]
    assert stages[-1].f_out == pytest.approx(10e6)
    # build Friis by hand from the per-stage numbers
    f_tot, g = 1.0, 1.0
    for s in stages[1:]:
        f_tot += (10 ** (s.nf_db / 10) - 1) / g
        g *= 10 ** (s.gain_db / 10)
    assert stages[-1].cum_nf_db == pytest.approx(10 * math.log10(f_tot), abs=1e-6)
    assert stages[-1].p_out_dbm == pytest.approx(-49.01, abs=0.02)
