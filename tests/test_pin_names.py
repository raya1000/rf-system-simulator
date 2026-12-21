"""Current schematic-capture exports: mixer in/lo/out, attenuator in/out, loop true/false."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from helpers import element, netlist
from rfsim import run_netlist
from rfsim.netlist import parse

EXAMPLE = Path(__file__).parent.parent / "examples" / "simple_rx.json"

NEW_PINS = {
    "mixer": {"RF": "in", "LO": "lo", "IF": "out"},
    "attenuator": {"1": "in", "2": "out"},
}


def new_style(data):
    """Rename pins the way the current schematic-capture symbols export them."""
    data = copy.deepcopy(data)
    for el in data["elements"]:
        rename = NEW_PINS.get(el["type"])
        if rename:
            el["pins"] = [{**p, "name": rename[p["name"]]} for p in el["pins"] if p["name"] in rename]
    return data


def test_new_pin_names_give_the_same_result():
    data = json.load(open(EXAMPLE))
    old = run_netlist(parse(data), noise=False)
    new = run_netlist(parse(new_style(data)), noise=False)
    mixer = next(e for e in new_style(data)["elements"] if e["type"] == "mixer")
    assert [p["name"] for p in mixer["pins"]] == ["in", "lo", "out"]
    assert new.graph.order == old.graph.order
    for net, sig in old.nets.items():
        for fc, x in sig.comps.items():
            assert np.allclose(new.nets[net].comps[fc], x)
    assert new.signal("N006").power_dbm(10e6) == pytest.approx(-49.01, abs=0.02)


@pytest.mark.parametrize("loop,expect_sound_late", [("true", True), ("false", False), ("1", True), ("0", False)])
def test_audio_file_loop_accepts_true_false(tmp_path, loop, expect_sound_late):
    rate = 8000
    t = np.arange(rate // 10) / rate  # 0.1 s of tone
    wavfile.write(tmp_path / "tone.wav", rate, (0.5 * 32767 * np.sin(2 * np.pi * 1000 * t)).astype(np.int16))
    nl = netlist(element("S1", "audio_file", [("+", "m"), ("-", "0")], file="tone.wav", amplitude=1, loop=loop),
                 directives=".sim fs=100k tstop=300m noise=0")
    x = run_netlist(nl, base_dir=str(tmp_path)).signal("m").comps[0.0].real
    late = x[int(0.2 * 100e3):]
    assert (np.max(np.abs(late)) > 0.4) == expect_sound_late
