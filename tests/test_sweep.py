"""General parameter sweeps against hand calculations."""

import csv

import numpy as np
import pytest
from helpers import element, netlist, source

from rfsim.cli import main
from rfsim.sweep import (default_measures, format_sweep, measure, parse_measures, parse_sweep_directive,
                         parse_values, plot_sweep, run_sweep, split_target, write_csv)


def chain(directives=".sim fs=100k tstop=5m noise=0"):
    return netlist(source("V1", "A", "10M", -30),
                   element("AT1", "attenuator", [("in", "A"), ("out", "B")], db=3),
                   element("A1", "rf_amp", [("in", "B"), ("out", "C")], gain=20, nf=4, oip3=30),
                   directives=directives)


def test_parsing():
    assert parse_values("0:2.5:10") == [0, 2.5, 5, 7.5, 10]
    assert parse_values("10:-5:0") == [10, 5, 0]
    assert parse_values("10.7M, 1k, -3dB, 2MHz") == [10.7e6, 1e3, -3, 2e6]
    assert parse_values("16qam,8psk,Bessel") == ["16qam", "8psk", "Bessel"]  # names, not numbers
    for bad in ("0:-1:10", "0:0:10", "1:2", ""):
        with pytest.raises(ValueError):
            parse_values(bad)
    assert split_target("U1.A1.gain") == ("U1.A1", "gain")
    assert parse_measures("power(N1, 10M), nf") == ["power(N1, 10M)", "nf"]
    params, meas = parse_sweep_directive(".sim fs=1k\n.sweep AT1.db=0:1:2 A1.gain=5,6 measure=power(N1, 1M), nf")
    assert params == {"AT1.db": [0, 1, 2], "A1.gain": [5, 6]} and meas == ["power(N1, 1M)", "nf"]


def test_attenuation_sweep_moves_level_and_noise_figure():
    res = run_sweep(chain(), {"AT1.db": [0, 10, 20]}, ["power(C)", "power(C,10M)", "gain", "nf", "iip3", "oip3"])
    loss = np.array([0, 10, 20])
    np.testing.assert_allclose(res.column("power(C)"), -30 - loss + 20, atol=0.01)
    np.testing.assert_allclose(res.column("power(C,10M)"), -30 - loss + 20, atol=0.02)
    np.testing.assert_allclose(res.column("gain"), 20 - loss, atol=0.01)
    np.testing.assert_allclose(res.column("nf"), 4 + loss, atol=0.01)  # a pad ahead adds its loss
    np.testing.assert_allclose(res.column("iip3"), 10 + loss, atol=0.01)
    np.testing.assert_allclose(res.column("oip3"), 30, atol=0.01)
    assert not res.warnings


def test_two_parameters_give_a_family_of_curves(tmp_path):
    res = run_sweep(chain(), {"AT1.db": [0, 5, 10], "A1.gain": [10, 20]}, ["power(C)"])
    assert res.points[:4] == [(0, 10), (5, 10), (10, 10), (0, 20)]  # the first varies fastest
    curves = res.curves("power(C)")
    assert [c[0] for c in curves] == ["A1.gain = 10", "A1.gain = 20"]
    np.testing.assert_allclose(curves[1][2] - curves[0][2], 10, atol=0.01)
    with open(write_csv(res, tmp_path / "s.csv")) as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["AT1.db", "A1.gain", "power(C) [dBm]"] and len(rows) == 7
    plot_sweep(res, str(tmp_path / "s.png"))
    assert (tmp_path / "s.png").stat().st_size > 5000


def test_frequency_steps_of_a_few_hertz_are_kept():
    """10.7 MHz needs more digits than %g: 5 Hz steps must reach the block unrounded."""
    nl = netlist(source("V1", "A", "10.7M", 0), element("AT1", "attenuator", [("in", "A"), ("out", "B")], db=0),
                 directives=".sim fs=1k tstop=1 noise=0")
    f = [10.7e6, 10.700005e6, 10.70001e6]
    res = run_sweep(nl, {"V1.freq": f}, ["freq(B)"])
    np.testing.assert_allclose(res.column("freq(B)"), f, atol=1e-3)


def test_filter_response_and_text_values():
    nl = netlist(source("V1", "A", "10M", 0),
                 element("X1", "lpf", [("in", "A"), ("out", "B")], f0="10M", order=3, type="Butterworth"),
                 directives=".sim fs=100k tstop=5m noise=0")
    res = run_sweep(nl, {"V1.freq": [5e6, 10e6, 20e6]}, ["power(B)"])
    want = -10 * np.log10(1 + np.array([0.5, 1, 2]) ** 6)
    np.testing.assert_allclose(res.column("power(B)"), want, atol=0.02)
    kinds = run_sweep(nl, {"X1.type": ["Butterworth", "Chebyshev"]}, ["power(B)"])
    np.testing.assert_allclose(kinds.column("power(B)"), [-3.01, -0.5], atol=0.02)
    assert "Chebyshev" in format_sweep(kinds)


def test_directive_defaults_progress_and_stop():
    nl = chain(".sim fs=100k tstop=1m noise=0\n.sweep AT1.db=0:1:9 measure=power(C)")
    seen = []
    res = run_sweep(nl, progress=lambda i, n: seen.append((i, n)) or i < 3)
    assert seen == [(1, 10), (2, 10), (3, 10)] and len(res.data) == 3
    assert run_sweep(chain(), {"AT1.db": [0]}).measures == ["power(C)", "gain", "nf"]


def test_mistakes_are_reported():
    with pytest.raises(KeyError, match="AT9"):
        run_sweep(chain(), {"AT9.db": [0]})
    with pytest.raises(ValueError, match="one or two"):
        run_sweep(chain())
    with pytest.raises(ValueError, match="unknown measurement"):
        run_sweep(chain(), {"AT1.db": [0]}, ["colour"])
    with pytest.raises(ValueError, match="no net named"):
        run_sweep(chain(), {"AT1.db": [0]}, ["power(ZZ)"])
    res = run_sweep(chain(), {"AT1.dB_loss": [0, 1]}, ["power(C)"])
    assert any("dB_loss" in w for w in res.warnings)


def test_digital_measures():
    from pathlib import Path

    ex = Path(__file__).resolve().parent.parent / "examples" / "qpsk_ber.json"
    res = run_sweep(ex, {"X1.ebn0": [4, 100]}, ["ber", "mer", "evm"], tstop=2)
    assert 0.008 < res.column("ber")[0] < 0.018 and res.column("ber")[1] == 0  # theory 0.0125
    assert res.column("evm")[1] < res.column("evm")[0]
    import rfsim

    one = rfsim.run(ex, tstop=1)
    assert default_measures(one) == ["ber", "evm"] and measure(one, "ber") >= 0


def test_command_line(tmp_path, capsys):
    from pathlib import Path

    ex = Path(__file__).resolve().parent.parent / "examples" / "simple_rx.json"
    main(["sweep", str(ex), "--set", "AT1.db=60,70", "--measure", "power(N006),nf", "--out", str(tmp_path)])
    assert "AT1.db" in capsys.readouterr().out
    assert {p.name for p in tmp_path.iterdir()} == {"simple_rx_sweep.csv", "simple_rx_sweep.png"}
