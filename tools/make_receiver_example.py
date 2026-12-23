"""Write the hierarchical receiver example and its (synthetic) S-parameter files.

    python tools/make_receiver_example.py
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import signal as sps

OUT = Path(__file__).resolve().parent.parent / "examples"


def el(refdes, type_, pins, **props):
    return {"refdes": refdes, "type": type_,
            "pins": [{"number": i + 1, "name": n, "net": net} for i, (n, net) in enumerate(pins)],
            "props": {k: str(v) for k, v in props.items()}}


def diagram(name, title, elements, directives=""):
    nets = sorted({p["net"] for e in elements for p in e["pins"]})
    data = {"format": "schemcap-circuit", "version": 1, "title": title, "ground": "0", "nets": nets,
            "elements": elements, "directives": directives}
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def s2p(name, comment, f, s11, s21, s12, s22, noise=""):
    def db(v):
        return f"{20 * math.log10(max(abs(v), 1e-9)):.4f} {math.degrees(np.angle(v)):.3f}"

    rows = [f"{x / 1e6:.6f} {db(a)} {db(b)} {db(c)} {db(d)}" for x, a, b, c, d in zip(f, s11, s21, s12, s22)]
    (OUT / name).write_text("\n".join([f"! {c}" for c in comment] + ["# MHz S DB R 50", *rows]) + "\n" + noise)


def main():
    # 4-pole 6 kHz filter at 10.7 MHz, 2 dB insertion loss, every 200 Hz
    f0, bw = 10.7e6, 6e3
    z, p, k = sps.cheby1(4, 0.5, 2 * np.pi * np.array([f0 - bw / 2, f0 + bw / 2]), "bandpass", analog=True, output="zpk")
    f = np.arange(f0 - 30e3, f0 + 30.1e3, 200.0)
    h = sps.freqs_zpk(z, p, k, 2 * np.pi * f)[1] * 10 ** (-2 / 20)
    refl = np.sqrt(np.clip(0.98 - np.abs(h) ** 2, 0, 1))
    s2p("crystal_filter_10m7.s2p", ["Synthetic data for the rfsim examples, not a real part",
                                    "10.7 MHz crystal filter: 4 poles, 6 kHz, 2 dB insertion loss"], f, refl, h, h, refl)
    # broadband amplifier rolling off slowly, 1.5 ns delay, with noise parameters
    f = np.array([1, 5, 10, 20, 50, 100, 200, 500]) * 1e6
    g = 10 ** (18 / 20) / np.sqrt(1 + (f / 400e6) ** 2) * np.exp(1j * (np.pi - 2 * np.pi * f * 1.5e-9))
    one = np.ones(len(f))
    noise = "! noise: f, Fmin dB, |Gopt|, angle, Rn/50\n1 1.5 0.2 20 0.15\n100 1.6 0.2 30 0.15\n500 2.2 0.3 80 0.2\n"
    s2p("lna.s2p", ["Synthetic data for the rfsim examples, not a real part", "Broadband low-noise amplifier, 18 dB"],
        f, 0.15 * one, g, 0.02 * one, 0.2 * one, noise)

    sim = ".sim fs=100k tstop=50m settle=10m noise=1"
    diagram("front_end.json", "Front end", [
        el("V1", "vsin", [("+", "in"), ("-", "0")], freq="14.2M", power=-60),  # test source, for use by itself
        el("X1", "bpf", [("in", "in"), ("out", "N001")], f0="14.2M", bw="1M", order=2),
        el("X2", "sparam2", [("1", "N001"), ("2", "N002"), ("gnd", "0")], file="lna.s2p", z0=50),
        el("MX1", "mixer", [("in", "N002"), ("lo", "lo"), ("out", "out")], gain=-7, nf=7, iip3=15, plo=7),
        el("V2", "vsin", [("+", "lo"), ("-", "0")], freq="24.9M", power=7)], sim)
    diagram("if_strip.json", "IF strip", [
        el("V1", "vsin", [("+", "in"), ("-", "0")], freq="10.7M", power=-50),
        el("X1", "sparam2", [("1", "in"), ("2", "N001"), ("gnd", "0")], file="crystal_filter_10m7.s2p", z0=50),
        el("A1", "rf_amp", [("in", "N001"), ("out", "out")], gain=30, nf=4, oip3=25)], sim)
    diagram("receiver.json", "14.2 MHz receiver", [
        el("V1", "vsin", [("+", "ANT"), ("-", "0")], freq="14.2M", power=-80),
        el("V2", "vsin", [("+", "LO"), ("-", "0")], freq="24.9M", power=7),
        el("U1", "subsys_lo", [("in", "ANT"), ("lo", "LO"), ("out", "IF1")], file="front_end.json"),
        el("U2", "subsys", [("in", "IF1"), ("out", "IF2")], file="if_strip.json"),
        el("U3", "subsys", [("in", "IF2"), ("out", "IFOUT")], file="if_strip.json", params="A1.gain=20")],
        sim + "\n.sweep V1.freq=14.19M:500:14.21M measure=power(IF2),power(IFOUT)")


if __name__ == "__main__":
    main()
