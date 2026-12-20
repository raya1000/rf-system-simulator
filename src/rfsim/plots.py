"""Matplotlib views: per-net waveform and spectrum, and the signal train."""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import blackmanharris, flattop

from .engine import Result
from .signal import Signal

FLOOR_DBM = -200.0


def component_spectrum(sig: Signal, fc: float, window=blackmanharris,
                       start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fine spectrum of one carrier: (absolute freq Hz, dBm per bin).

    The window is scaled for tone amplitude, so a pure tone reads its power.
    ``start`` skips that many samples at the beginning of the record.
    """
    x = sig.comps[fc][start:]
    n = len(x)
    w = window(n) if n > 1 else np.ones(1)
    if fc == 0.0:
        X = np.fft.rfft(x.real * w) / w.sum()
        f = np.fft.rfftfreq(n, 1 / sig.fs)
        p_w = 2 * np.abs(X) ** 2 / sig.z0
        p_w[0] /= 2
    else:
        X = np.fft.fftshift(np.fft.fft(x * w)) / w.sum()
        f = fc + np.fft.fftshift(np.fft.fftfreq(n, 1 / sig.fs))
        p_w = np.abs(X) ** 2 / (2 * sig.z0)
    return f, 10 * np.log10(np.maximum(p_w, 1e-30)) + 30


def tone_power_dbm(sig: Signal, f: float, start: float = 0.0) -> float:
    """Power of the spectral line nearest ``f`` (flat-top window, +/- 3 bins)."""
    key = sig.key_for(f)
    if key not in sig.comps:
        return -np.inf
    skip = int(round(start * sig.fs))
    freqs, p = component_spectrum(sig, key, flattop, skip)
    near = np.abs(freqs - f) <= 3 * sig.fs / (sig.n - skip)
    return float(np.max(p[near])) if np.any(near) else -np.inf


def waveform_window(sig: Signal, span_db: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Short slice of the rebuilt RF voltage: a few cycles of the main tones."""
    rows = [(f, p) for f, p in sig.table() if f > 0]
    if not rows:
        t = sig.t[: min(sig.n, 1000)]
        return t, sig.passband(t)
    top = rows[0][1]
    main = [f for f, p in rows if p >= top - span_db]
    t_win = 4.0 / min(main)
    fsamp = 25.0 * max(main)
    n = int(min(20000, max(200, t_win * fsamp)))
    t = np.linspace(0, t_win, n, endpoint=False)
    return t, sig.passband(t)


def _freq_scale(fmax: float) -> tuple[float, str]:
    for scale, unit in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if fmax >= scale:
            return scale, unit
    return 1.0, "Hz"


def _time_scale(tmax: float) -> tuple[float, str]:
    for scale, unit in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns")):
        if tmax >= scale:
            return scale, unit
    return 1e-12, "ps"


def plot_net(result: Result, net: str, axes=None, fmax: float | None = None):
    import matplotlib.pyplot as plt

    sig = result.nets[net]
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    ax_t, ax_f, ax_z = axes
    label = result.graph.net_label(net)

    t, v = waveform_window(sig)
    ts, tu = _time_scale(t[-1] if len(t) else 1.0)
    ax_t.plot(t / ts, v, lw=1)
    ax_t.set_xlabel(f"time ({tu})")
    ax_t.set_ylabel("V")
    ax_t.set_title(label, fontsize=9, loc="left")
    ax_t.grid(alpha=0.3)

    rows = [(f, p) for f, p in sig.table() if p > FLOOR_DBM]
    if fmax is None:
        fmax = max([f for f, _ in rows] + [1.0]) * 1.15
    fsc, fu = _freq_scale(fmax)
    floor = min([p for _, p in rows] + [-100.0]) - 20
    for f, p in rows:
        ax_f.vlines(f / fsc, floor, p, lw=2)
        ax_f.annotate(f"{p:.1f}", (f / fsc, p), textcoords="offset points", xytext=(0, 3),
                      ha="center", fontsize=7)
    ax_f.set_xlim(0, fmax / fsc)
    ax_f.set_ylim(floor, max([p for _, p in rows] + [floor + 10]) + 15)
    ax_f.set_xlabel(f"frequency ({fu})")
    ax_f.set_ylabel("dBm per carrier")
    ax_f.set_title("spectrum overview", fontsize=9, loc="left")
    ax_f.grid(alpha=0.3)

    if rows:
        main = rows[0][0]
        f, p = component_spectrum(sig, main)
        ax_z.plot((f - main) / 1e3, p, lw=0.8)
        ax_z.set_xlabel(f"offset from {main / 1e6:g} MHz (kHz)")
        ax_z.set_ylabel("dBm per bin")
        ax_z.set_title(f"fine spectrum, RBW {result.settings.fs / sig.n:g} Hz bins", fontsize=9, loc="left")
        ax_z.grid(alpha=0.3)
    return axes


def plot_signal_train(result: Result, nets: list[str] | None = None, path: str | None = None):
    import matplotlib.pyplot as plt

    nets = nets or result.graph.nets_in_order()
    fmax = max([f for n in nets for f, p in result.nets[n].table() if p > FLOOR_DBM] + [1.0]) * 1.15
    fig, axes = plt.subplots(len(nets), 3, figsize=(16, 2.9 * len(nets)), squeeze=False)
    for row, net in zip(axes, nets):
        plot_net(result, net, row, fmax=fmax)
    title = result.graph.netlist.title or "RF system"
    fig.suptitle(f"{title}: signal train", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    if path:
        fig.savefig(path, dpi=110)
    return fig
