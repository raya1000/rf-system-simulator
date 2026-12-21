"""Analog modulation phase: modulators, demodulators, audio, direct passband mode."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.special import jv

import rfsim
from helpers import element, netlist
from rfsim import run_netlist
from rfsim.audio import save_wav
from rfsim.units import vpeak_to_dbm

EXAMPLES = Path(__file__).parent.parent / "examples"
SETTLE = 0.05  # s skipped before measuring, past filter and Hilbert start-up


def msg(ref="V1", net="m", f="1k", amp=1.0):
    return element(ref, "vsin", [("+", net), ("-", "0")], freq=f, amplitude=amp)


def modulated(kind, demod=None, directives=".sim fs=100k tstop=200m noise=0", **props):
    els = [msg(), element("MOD1", kind, [("in", "m"), ("out", "rf")], fc="10M", power=0, **props)]
    if demod:
        dkind, dprops = demod
        els.append(element("D1", dkind, [("in", "rf"), ("out", "bb")], **{"fc": "10M", **dprops}))
    return run_netlist(netlist(*els, directives=directives))


def test_am_sidebands_and_envelope_detector():
    res = modulated("am_mod", ("envelope_det", {}), index=0.5)
    assert res.tone_dbm("rf", 10e6) == pytest.approx(0.0, abs=0.02)
    sb = 20 * math.log10(0.5 / 2)
    assert res.tone_dbm("rf", 10.001e6) == pytest.approx(sb, abs=0.02)
    assert res.tone_dbm("rf", 9.999e6) == pytest.approx(sb, abs=0.02)
    a = math.sqrt(2 * 50 * 1e-3)  # 0 dBm carrier, volts peak
    assert res.tone_dbm("bb", 1e3) == pytest.approx(vpeak_to_dbm(a * 0.5), abs=0.02)


def test_dsb_suppresses_the_carrier():
    res = modulated("dsb_mod")
    assert res.tone_dbm("rf", 10.001e6) == pytest.approx(-6.02, abs=0.02)
    assert res.tone_dbm("rf", 10e6) < -150


@pytest.mark.parametrize("side,keep,drop", [("usb", 10.001e6, 9.999e6), ("lsb", 9.999e6, 10.001e6)])
def test_ssb_keeps_one_sideband(side, keep, drop):
    res = modulated("ssb_mod", sideband=side)
    p_keep = res.tone_dbm("rf", keep, start=SETTLE)
    assert p_keep == pytest.approx(0.0, abs=0.02)
    assert res.tone_dbm("rf", drop, start=SETTLE) < p_keep - 80


def test_product_detector_bfo_offset_shifts_pitch():
    res = modulated("ssb_mod", ("product_det", {"fc": "9.9995M"}), sideband="usb")
    a = math.sqrt(2 * 50 * 1e-3)
    assert res.tone_dbm("bb", 1.5e3, start=SETTLE) == pytest.approx(vpeak_to_dbm(a), abs=0.05)


def test_fm_bessel_null_and_discriminator():
    beta = 2.404826  # first zero of J0
    dev = beta * 1e3
    res = modulated("fm_mod", ("fm_det", {"deviation": dev}), deviation=dev)
    assert res.tone_dbm("rf", 10e6) < -60
    assert res.tone_dbm("rf", 10.001e6) == pytest.approx(20 * math.log10(jv(1, beta)), abs=0.02)
    assert res.tone_dbm("bb", 1e3) == pytest.approx(vpeak_to_dbm(1.0), abs=0.02)


def test_fm_frames_match_whole_record():
    whole = modulated("fm_mod", ("fm_det", {"deviation": 3e3}), deviation=3e3)
    framed = modulated("fm_mod", ("fm_det", {"deviation": 3e3}),
                       directives=".sim fs=100k tstop=200m noise=0 frame=1000", deviation=3e3)
    for net in ("rf", "bb"):
        for k, x in whole.signal(net).comps.items():
            assert np.max(np.abs(x - framed.signal(net).comps[k])) < 1e-6


def test_pm_carrier_and_detector():
    res = modulated("pm_mod", ("pm_det", {"sensitivity": 1.0}), sensitivity=1.0)
    assert res.tone_dbm("rf", 10e6) == pytest.approx(20 * math.log10(jv(0, 1.0)), abs=0.02)
    assert res.tone_dbm("bb", 1e3) == pytest.approx(vpeak_to_dbm(1.0), abs=0.02)


def test_passband_mode_matches_envelope_mode():
    res = rfsim.run(EXAMPLES / "simple_rx_passband.json", noise=False)
    assert res.settings.mode == "passband"
    assert res.tone_dbm("N006", 10e6, start=2e-6) == pytest.approx(-49.01, abs=0.02)
    assert res.tone_dbm("N006", 90e6, start=2e-6) == pytest.approx(-62.25, abs=0.02)


def test_passband_planner_picks_sample_rate():
    res = rfsim.run(EXAMPLES / "simple_rx.json", mode="passband", noise=False)
    assert res.settings.fs >= 2 * 300e6  # room for the mixer's sum and harmonics
    assert res.settings.tstop == pytest.approx(10e-6)


def test_examples_recover_their_audio():
    am = rfsim.run(EXAMPLES / "am_link.json", noise=False)
    assert am.tone_dbm("AUDIO", 1e3, start=SETTLE) == pytest.approx(vpeak_to_dbm(1e-3 * 0.8), abs=0.05)
    fm = rfsim.run(EXAMPLES / "fm_link.json", noise=False)
    assert fm.tone_dbm("AUDIO", 1e3, start=SETTLE) == pytest.approx(vpeak_to_dbm(1.0), abs=0.05)
    ssb = rfsim.run(EXAMPLES / "ssb_link.json", noise=False)
    for f in (700, 1900):
        assert ssb.tone_dbm("AUDIO", f, start=SETTLE) == pytest.approx(-46.02, abs=0.15)


def test_wav_round_trip_through_audio_file_source(tmp_path):
    rate = 8000
    t = np.arange(rate) / rate
    wavfile.write(tmp_path / "tone.wav", rate, (0.5 * 32767 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16))
    nl = netlist(element("S1", "audio_file", [("+", "m"), ("-", "0")], file="tone.wav", amplitude=1),
                 element("MOD1", "am_mod", [("in", "m"), ("out", "rf")], fc="10M", power=0, index=1),
                 directives=".sim fs=100k tstop=500m noise=0")
    res = run_netlist(nl, base_dir=str(tmp_path))
    # 0.5 full scale tone -> sidebands at 20 log10(0.5 / 2) relative to the carrier
    assert res.tone_dbm("rf", 10.001e6) == pytest.approx(20 * math.log10(0.25), abs=0.05)
    out = save_wav(res.signal("m"), tmp_path / "out.wav")
    r, data = wavfile.read(out)
    assert r == 48000 and len(data) == pytest.approx(0.5 * 48000, abs=2)
