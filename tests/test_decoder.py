"""Data decoder: every code, direct, in noise and over a radio link."""

import numpy as np
import pytest
from helpers import element, netlist

from rfsim import digital as dg
from rfsim import linecode as lc
from rfsim import run
from rfsim.engine import run_netlist
from rfsim.linedecode import find_timing, pulse_means
from rfsim.sweep import default_measures, measure

SIM = ".sim fs=48k tstop=0.5 noise=0"


def link(enc=None, dec=None, sim=SIM, middle=(), net="LINE", frame=0):
    return run_netlist(netlist(
        element("U1", "data_enc", [("out", "LINE")], **{"bit_rate": 1200, "data": "prbs11", **(enc or {})}),
        *middle, element("U5", "data_dec", [("in", net), ("out", "DATA")], **(dec or {})),
        directives=sim), frame=frame)


def values(res, ref="U5"):
    return res.loops[ref].values


# ---------------------------------------------------------------- pulses

def test_pulse_means_with_fractional_pulses():
    x = np.repeat([1.0, -1.0, 1.0], 5)
    assert np.allclose(pulse_means(x, 5, 0), [1, -1, 1])
    assert np.allclose(pulse_means(x, 2.5, 0), [1, 1, -1, -1, 1, 1])
    assert np.allclose(pulse_means(x, 5, 2.5), [0, 0])


@pytest.mark.parametrize("late", [0, 3, 9.3, 17, 19])
def test_find_timing(late):
    chips = 2.0 * dg.data_bits("prbs9", 400) - 1
    k = np.floor((np.arange(7900) - late) / 20).astype(int)
    x = chips[np.clip(k, 0, None)] + np.random.default_rng(1).normal(0, 1, 7900)
    off = (find_timing(x, 20) - late + 10) % 20 - 10
    assert abs(off) < 1.5


# ---------------------------------------------------------------- the block

@pytest.mark.parametrize("frame", [0, 777])
@pytest.mark.parametrize("code", lc.CODES)
def test_recovers_the_data(code, frame):
    res = link({"code": code}, frame=frame)
    assert not res.warnings
    assert values(res)["ber"] == 0 and values(res).get("violations", 0) == 0
    late = lc.LineEncoder(code).group * 40  # one bit or one group, in samples
    out = res.nets["DATA"].comps[0.0].real
    bits = dg.data_bits("prbs11", 600)
    at = late + 20 + 40 * np.arange((len(out) - late) // 40)
    n = len(at) - 16  # the last group may be cut off by the end of the record
    assert np.array_equal(out[at][:n], bits[:n])
    assert "0 errors" in res.report()


@pytest.mark.parametrize("line", lc.LINE_CODES)
@pytest.mark.parametrize("first_bit", lc.BIT_ORDERS)
@pytest.mark.parametrize("code", lc.BLOCK_CODES)
def test_block_codes_over_every_line_code(code, line, first_bit):
    res = link({"code": code, "line": line, "first_bit": first_bit})
    assert not res.warnings and values(res) == {"violations": 0, "ber": 0}


@pytest.mark.parametrize("code", lc.CODES)
@pytest.mark.parametrize("levels", [{"high": 0, "low": 5}, {"high": 0.02, "low": 0.01}])
def test_levels_need_no_setting(code, levels):
    if code == "bipolar":
        levels = {"high": levels["low"]}
    assert values(link({"code": code, **levels}))["ber"] == 0


def test_settings_can_be_given_by_hand():
    """No parameters come from the encoder here, and a wrong polarity shows."""
    res = link({"code": "manchester"}, {"code": "manchester", "bit_rate": 1200, "polarity": "inverted"})
    assert values(res)["ber"] > 0.3
    res = link({"code": "manchester", "high": -1, "low": 1}, {"polarity": "normal"})
    assert values(res)["ber"] > 0.3
    for t, ok in ((0, True), (0.9, True), (3, False)):
        assert (values(link({"code": "nrz-l"}, {"threshold": t}))["ber"] == 0) == ok


@pytest.mark.parametrize("code, enough", [("nrz-l", 9.6), ("manchester", 9.6), ("8b10b", 9.6), ("bipolar", 14)])
def test_noise(code, enough):
    """In white noise the errors follow the matched-filter theory for rectangular pulses."""
    res = link({"code": code, "bit_rate": 4800, "data": "prbs15"}, sim=".sim fs=48k tstop=8 noise=0")
    clean = res.nets["LINE"].comps[0.0].real
    dec, enc = res.graph.blocks["U5"], res.graph.blocks["U1"].encoder
    samples = 10 * enc.group / enc.chips  # per pulse
    rng = np.random.default_rng(3)

    def ber(db):  # pulse energy to noise density
        sigma = np.sqrt(samples / 2 / 10 ** (db / 10))
        dec.warnings.clear()
        dec._decode(clean + rng.normal(0, sigma, len(clean)))
        return dec.loop_status.values["ber"]

    assert ber(enough) < 1e-3
    if code == "nrz-l":
        assert ber(4) == pytest.approx(float(dg.ber_theory("bpsk", 4)), rel=0.2)
    if code == "bipolar":  # levels 0 and +-A, 1.5 errors per 2 bits of the binary case at a quarter of the energy
        assert ber(10) == pytest.approx(1.5 * float(dg.ber_theory("bpsk", 10 - 6.02)), rel=0.2)
    if code == "manchester":  # both halves add up: 3 dB more energy per bit
        assert ber(1) == pytest.approx(float(dg.ber_theory("bpsk", 4)), rel=0.2)


@pytest.mark.parametrize("code, rate", [("nrz-l", 4800), ("nrz-i", 4800), ("manchester", 9600),
                                        ("diff-manchester", 9600), ("4b5b", 6000), ("8b10b", 6000)])
@pytest.mark.parametrize("scheme, bits", [("bpsk", 1), ("qpsk", 2), ("gmsk", 1)])
@pytest.mark.parametrize("delay", ["0", "1.28125m"])
def test_over_a_radio_link(code, rate, scheme, bits, delay):
    """The demodulator starts part way through a word, at any pulse and at any timing."""
    middle = [element("U2", "dig_mod", [("out", "TX"), ("in", "LINE")], scheme=scheme, symbol_rate=rate / bits,
                      data="external"),
              element("X1", "channel", [("in", "TX"), ("out", "RX")], delay=delay),
              element("U3", "dig_demod", [("in", "RX"), ("out", "RXD")])]
    res = link({"code": code, "bit_rate": 4800}, middle=middle, net="RXD", sim=".sim fs=96k tstop=0.5 noise=0")
    assert not res.warnings
    assert res.measurements["U3"].errors == 0
    assert values(res)["ber"] == 0 and values(res).get("violations", 0) == 0
    assert measure(res, "ber(U5)") == 0 and measure(res, "ber") == 0


@pytest.mark.parametrize("code", lc.CODES)
def test_few_samples_per_pulse(code):
    enc = lc.LineEncoder(code)
    fs = 2.7 * 1200 * enc.chips / enc.group
    res = link({"code": code}, sim=f".sim fs={fs} tstop=0.5 noise=0")
    assert not res.warnings and values(res)["ber"] == 0 and values(res).get("violations", 0) == 0


def test_external_data_to_the_encoder():
    res = run_netlist(netlist(
        element("U0", "data_enc", [("out", "D")], data="prbs9"),
        element("U1", "data_enc", [("in", "D"), ("out", "LINE")], code="8b10b", data="external"),
        element("U5", "data_dec", [("in", "LINE"), ("out", "DATA")]),
        element("U6", "data_dec", [("in", "DATA"), ("out", "SAME")], code="nrz-l"), directives=SIM))
    assert not res.warnings and values(res)["ber"] == 0
    assert values(res, "U6")["ber"] == 0  # the decoded data are an nrz-l signal themselves


def test_decoder_alone_and_mistakes():
    def alone(**props):
        return run_netlist(netlist(element("V1", "vsin", [("+", "D"), ("-", "0")], freq=600, amplitude=1, phase=-90),
                                   element("U5", "data_dec", [("in", "D"), ("out", "DATA")], **props), directives=SIM))
    res = alone()  # 1010...
    assert "no data_enc upstream" in res.report() and "ber" not in values(res)
    assert set(np.diff(res.nets["DATA"].comps[0.0].real[1000:20000].round())) == {-1, 0, 1}
    for props, message in (({"code": "x"}, "unknown code"), ({"bit_rate": -1}, "bit_rate"),
                           ({"polarity": "up"}, "polarity")):
        with pytest.raises(ValueError, match=f"U5: .*{message}"):
            alone(**props)
    assert any("samples per pulse" in w for w in alone(bit_rate="40k").warnings)
    res = run_netlist(netlist(element("U5", "data_dec", [("in", "D"), ("out", "DATA")]), directives=SIM))
    assert any("never changes" in w for w in res.warnings)
    wrong = link({"code": "nrz-l"}, {"code": "8b10b", "line": "nrz-l"})
    assert any("breaks the rules" in w for w in wrong.warnings)


def test_built_in_modulator_data_hide_the_encoder():
    """The modulator ignores its input, so the encoder's data never reach the decoder."""
    middle = [element("U2", "dig_mod", [("out", "TX"), ("in", "LINE")], scheme="bpsk", symbol_rate=1200),
              element("U3", "dig_demod", [("in", "TX"), ("out", "RXD")])]
    res = link(middle=middle, net="RXD")
    assert "no data_enc upstream" in res.report()


def test_ber_measure_without_a_digital_receiver():
    res = link({"code": "4b5b"})
    assert default_measures(res) == ["ber"] and measure(res, "ber") == 0


def test_example():
    res = run("examples/encoded_link.json")
    assert not res.warnings and values(res, "U4")["ber"] == 0
