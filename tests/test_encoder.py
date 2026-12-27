"""Data encoder: line codes, block codes and the block in a diagram."""

import numpy as np
import pytest
from helpers import element, netlist

from rfsim import digital as dg
from rfsim import run
from rfsim import linecode as lc
from rfsim.engine import run_netlist

BITS = np.array([0, 1, 0, 0, 1, 1, 1, 0])


def text(chips):
    return "".join({1: "+", 0: "0", -1: "-"}[int(c)] for c in chips)


def word(row):
    return "".join(map(str, row))


# ---------------------------------------------------------------- the codes

@pytest.mark.parametrize("code, chips", [
    ("nrz-l", "0+00+++0"),
    ("nrz-i", "0+++0+00"),
    ("manchester", "+0" "0+" "+0" "+0" "0+" "0+" "0+" "+0"),
    ("diff-manchester", "+0" "0+" "0+" "0+" "+0" "0+" "+0" "+0"),
    ("bipolar", "0+00-+-0"),
])
def test_line_codes_worked_by_hand(code, chips):
    assert text(lc.LineEncoder(code).encode(BITS)) == chips


def test_diff_manchester_changes_at_the_start_of_zeros_only():
    bits = dg.data_bits("prbs9", 511)
    chips = lc.diff_manchester(bits)
    first, second = chips[::2], chips[1::2]
    assert np.all(first != second)
    assert np.array_equal(first != np.concatenate([[0], second[:-1]]), bits == 0)


def test_bipolar_marks_alternate():
    chips = lc.bipolar(dg.data_bits("prbs9", 511))
    marks = chips[chips != 0]
    assert marks[0] == 1 and np.all(marks[1:] == -marks[:-1])


def test_4b5b_words():
    assert word(lc.encode_4b5b(np.array([0x0, 0x5, 0xF]))) == "11110" "01011" "11101"
    assert len({word(r) for r in lc.TABLE_4B5B}) == 16
    # any sequence, sent as nrz-i, has no more than three bits without a change
    v = np.random.default_rng(1).integers(0, 16, 50_000)
    assert "0000" not in word(lc.encode_4b5b(v))


@pytest.mark.parametrize("name, byte, negative, positive", [
    ("D0.0", 0x00, "1001110100", "0110001011"),
    ("D21.5", 0xB5, "1010101010", "1010101010"),
    ("D10.2", 0x4A, "0101010101", "0101010101"),
    ("D7.3", 0x67, "1110001100", "0001110011"),
    ("D17.7", 0xF1, "1000110111", "1000110001"),
    ("D11.7", 0xEB, "1101001110", "1101001000"),
])
def test_8b10b_words(name, byte, negative, positive):
    assert (word(lc.TABLE_8B10B[0][byte]), word(lc.TABLE_8B10B[1][byte])) == (negative, positive)


def test_8b10b_first_five_bits_follow_the_data():
    """With two or three ones in EDCBA, abcde repeats them. D.24 is the exception: its word belongs to D.7."""
    for x in set(range(32)) - {24}:
        abcde = f"{x:05b}"[::-1]
        if abcde.count("1") in (2, 3):
            assert lc._5B6B[x].startswith(abcde)


def test_8b10b_stream_is_balanced_with_short_runs():
    v = np.random.default_rng(2).integers(0, 256, 100_000)
    code = lc.encode_8b10b(v)
    rd = -1 + np.cumsum(2 * code.astype(int) - 1)
    assert set(rd[9::10]) == {-1, 1} and rd.min() == -3 and rd.max() == 3
    stream = word(code)
    assert "000000" not in stream and "111111" not in stream
    assert "0011111" not in stream and "1100000" not in stream  # the comma marks K characters only
    back = {}
    for table in lc.TABLE_8B10B:
        for byte, row in enumerate(table):
            assert back.setdefault(word(row), byte) == byte
    assert [back[stream[i:i + 10]] for i in range(0, 1000, 10)] == list(v[:100])


def test_first_bit_of_a_group():
    bits = np.array([1, 0, 0, 0])
    assert text(lc.LineEncoder("4b5b", "nrz-l").encode(bits)) == "+00+0"  # 8
    assert text(lc.LineEncoder("4b5b", "nrz-l", "lsb").encode(bits)) == "0+00+"  # 1
    byte = np.array([1, 0, 1, 0, 1, 1, 0, 1])  # B5 with the lsb first
    assert text(lc.LineEncoder("8B/10B").encode(byte)) == "+0+0+0+0+0"


@pytest.mark.parametrize("code", lc.CODES)
def test_coding_does_not_depend_on_later_bits(code):
    enc = lc.LineEncoder(code)
    bits = dg.data_bits("prbs11", 800)
    whole = enc.encode(bits)
    assert len(whole) == 800 // enc.group * enc.chips
    part = enc.encode(bits[:123])
    assert np.array_equal(part, whole[:len(part)])


# ---------------------------------------------------------------- the block

def encode(frame=0, directives=".sim fs=48k tstop=0.2 noise=0", **props):
    return run_netlist(netlist(element("U1", "data_enc", [("out", "LINE"), ("in", "N1")], **props),
                               directives=directives), frame=frame)


def line(res, net="LINE"):
    return res.nets[net].comps[0.0].real


@pytest.mark.parametrize("code", lc.CODES)
@pytest.mark.parametrize("frame", [0, 777])
def test_waveform_holds_each_pulse(code, frame):
    res = encode(frame, code=code, bit_rate="1200", data="prbs9")
    assert not res.warnings
    enc = lc.LineEncoder(code)
    rate = 1200 * enc.chips / enc.group
    chips = enc.encode(dg.data_bits("prbs9", 240))
    want = chips if code == "bipolar" else np.where(chips > 0, 1, -1)
    at = np.floor((np.arange(len(want)) + 0.5) * 48000 / rate).astype(int)
    assert np.array_equal(line(res)[at], want)
    assert set(np.unique(line(res))) == set(np.unique(want))
    assert f"{rate:g} pulses/s" in res.report()


def test_levels_and_line_code():
    assert set(line(encode(code="manchester", high=5, low=0))) == {0, 5}
    assert set(line(encode(code="bipolar", high=2, low=0.3))) == {-2, 0, 2}
    assert set(line(encode(code="4b5b", line="bipolar"))) == {-1, 0, 1}


def test_manchester_has_no_dc_and_nulls_at_twice_the_bit_rate():
    x = line(encode(code="manchester", bit_rate="1200", directives=".sim fs=48k tstop=4 noise=0"))
    assert abs(x.mean()) < 1e-9
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / 48000)
    band = lambda a, b: spec[(f >= a) & (f < b)].mean()  # noqa: E731
    assert band(800, 1000) > 100 * band(2390, 2410) and band(800, 1000) > 100 * band(1, 20)


@pytest.mark.parametrize("frame", [0, 777])
@pytest.mark.parametrize("code", lc.CODES)
def test_external_data(code, frame):
    """Data from another encoder's nrz-l output come out coded, one group later."""
    res = run_netlist(netlist(
        element("U1", "data_enc", [("in", "N1"), ("out", "D")], bit_rate=1200, data="prbs9"),
        element("U2", "data_enc", [("in", "D"), ("out", "LINE")], code=code, bit_rate=1200, data="external"),
        element("U3", "data_enc", [("out", "REF")], code=code, bit_rate=1200, data="prbs9"),
        directives=".sim fs=48k tstop=0.2 noise=0"), frame=frame)
    assert not res.warnings
    late = lc.LineEncoder(code).group * 40  # samples
    assert np.all(line(res)[:late] == 0)
    assert np.array_equal(line(res)[late:], line(res, "REF")[:-late])


@pytest.mark.parametrize("code, line_code, rate", [
    ("nrz-l", "", 4800), ("nrz-i", "", 4800), ("manchester", "", 9600), ("diff-manchester", "", 9600),
    ("4b5b", "nrz-l", 6000), ("4b5b", "", 6000), ("8b10b", "", 6000)])
@pytest.mark.parametrize("scheme, bits", [("bpsk", 1), ("qpsk", 2), ("gmsk", 1)])
def test_two_level_codes_drive_the_digital_modulator(code, line_code, rate, scheme, bits):
    res = run_netlist(netlist(
        element("U1", "data_enc", [("out", "D")], code=code, line=line_code, bit_rate=4800, data="prbs11"),
        element("U2", "dig_mod", [("out", "TX"), ("in", "D")], scheme=scheme, symbol_rate=rate / bits, data="external"),
        element("U3", "dig_demod", [("in", "TX"), ("out", "OUT")]),
        directives=".sim fs=96k tstop=0.5 noise=0"))
    assert not res.warnings
    chips = lc.LineEncoder(code, line_code).encode(dg.data_bits("prbs11", 2000))
    assert np.array_equal(res.graph.blocks["U2"].bits(1000), chips[:1000])
    assert res.measurements["U3"].errors == 0


def test_bipolar_into_a_two_level_input_warns():
    def go(**mod):
        return run_netlist(netlist(
            element("U1", "data_enc", [("out", "D")], code="bipolar"),
            element("U2", "dig_mod", [("out", "TX"), ("in", "D")], scheme="bpsk", symbol_rate=1200, **mod),
            directives=".sim fs=19.2k tstop=0.2 noise=0")).warnings
    assert any("three levels" in w and "dig_mod U2" in w for w in go(data="external"))
    assert not go()


def test_mistakes_are_explained():
    for props, message in (({"code": "5b6b"}, "unknown code"), ({"code": "4b5b", "line": "ami"}, "unknown line"),
                           ({"code": "4b5b", "first_bit": "middle"}, "unknown first_bit"),
                           ({"bit_rate": 0}, "bit_rate"), ({"data": "external", "data_delay": -1}, "data_delay")):
        with pytest.raises(ValueError, match=f"U1: .*{message}"):
            encode(**props)
    assert any("samples per pulse" in w for w in encode(code="manchester", bit_rate="20k").warnings)
    assert any("every bit is 0" in w for w in encode(data="external").warnings)


def test_examples():
    res = run("examples/line_codes.json")
    assert not res.warnings and len(res.nets) == 7
    res = run("examples/encoded_link.json")
    assert not res.warnings and res.measurements["U3"].errors == 0
