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


def _decimate_for_plot(t: np.ndarray, y: np.ndarray, max_points: int = 5000):
    step = max(1, len(t) // max_points)
    return t[::step], y[::step]


def _plot_time(ax, result: Result, sig: Signal, label: str) -> None:
    main = sig.strongest()
    ax.set_title(label, fontsize=9, loc="left")
    ax.grid(alpha=0.3)
    if main is None:
        return
    x = sig.comps[main]
    if main == 0.0:
        # baseband message or direct-passband RF: the last 2000 samples (after settling)
        k = min(sig.n, 2000)
        t = sig.t[-k:]
        v = x.real[-k:]
        what = "waveform"
    else:
        mag = np.abs(x)
        if np.std(mag) > 0.01 * np.mean(mag):
            k = min(sig.n, 2000)
            t, v = sig.t[-k:], mag[-k:]
            what = f"envelope |x| at {main / 1e6:g} MHz"
        else:
            t, v = waveform_window(sig)
            what = "RF waveform"
    t0 = t[0] if len(t) else 0.0
    ts, tu = _time_scale(max(t[-1] - t0, 1e-12) if len(t) else 1.0)
    ax.plot((t - t0) / ts, v, lw=1)
    ax.set_xlabel(f"time from {t0 * 1e3:.4g} ms ({tu})" if t0 else f"time ({tu})")
    ax.set_ylabel(f"V, {what}", fontsize=8)


def plot_net(result: Result, net: str, axes=None, fmax: float | None = None):
    """Three views of one net: time, spectrum overview, and fine spectrum of the main carrier."""
    import matplotlib.pyplot as plt

    sig = result.nets[net]
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    ax_t, ax_f, ax_z = axes
    _plot_time(ax_t, result, sig, result.graph.net_label(net))

    rows = [(f, p) for f, p in sig.table() if p > FLOOR_DBM]
    if fmax is None or (rows and all(f == 0.0 for f, _ in rows)):
        fmax = _overview_fmax(result, [sig])  # a baseband-only net gets its own 0..fs/2 axis
    fsc, fu = _freq_scale(fmax)
    floor = min([p for _, p in rows] + [-100.0]) - 20
    top = max([p for _, p in rows] + [floor + 10]) + 15
    skip = int(round(result.settings.settle * sig.fs))
    if 0.0 in sig.comps:
        f, p = component_spectrum(sig, 0.0, start=skip)
        ax_f.plot(f / fsc, p, lw=0.7)
        floor = min(floor, float(np.percentile(p, 5)) - 10)
    for f, p in rows:
        if f > 0:
            ax_f.vlines(f / fsc, floor, p, lw=2)
            ax_f.annotate(f"{p:.1f}", (f / fsc, p), textcoords="offset points", xytext=(0, 3),
                          ha="center", fontsize=7)
    ax_f.set_xlim(0, fmax / fsc)
    ax_f.set_ylim(floor, top)
    ax_f.set_xlabel(f"frequency ({fu})")
    ax_f.set_ylabel("dBm (per carrier; baseband per bin)", fontsize=8)
    ax_f.set_title("spectrum overview", fontsize=9, loc="left")
    ax_f.grid(alpha=0.3)

    if rows:
        main = rows[0][0]
        f, p = component_spectrum(sig, main, start=skip)
        rbw = f"RBW {result.settings.fs / (sig.n - skip):g} Hz bins"
        df = f[1] - f[0] if len(f) > 1 else 1.0
        if main == 0.0:
            ac = f > 20 * df  # skip DC and its window skirt
            fp = f[ac][np.argmax(p[ac])] if np.any(ac) else 0.0
            hi = min(f[-1], max(4 * fp, 40 * df))
            fsz, fuz = _freq_scale(hi)
            keep = f <= hi
            ax_z.plot(f[keep] / fsz, p[keep], lw=0.8)
            ax_z.set_xlabel(f"frequency ({fuz})")
            ax_z.set_title(f"baseband spectrum, {rbw}", fontsize=9, loc="left")
        else:
            # zoom to the occupied band: bins 20 dB over the median floor, times 3
            busy = np.abs(f[p > np.median(p) + 20] - main)
            half = min(sig.fs / 2, max(3 * (busy.max() if len(busy) else 0.0), 40 * df))
            keep = np.abs(f - main) <= half
            f, p = f[keep], p[keep]
            ax_z.plot((f - main) / 1e3, p, lw=0.8)
            ax_z.set_xlabel(f"offset from {main / 1e6:g} MHz (kHz)")
            ax_z.set_title(f"fine spectrum, {rbw}", fontsize=9, loc="left")
        ax_z.set_ylabel("dBm per bin")
        ax_z.grid(alpha=0.3)
    return axes


def _overview_fmax(result: Result, sigs: list[Signal]) -> float:
    if result.settings.mode == "passband":
        return result.settings.fs / 2
    f = max([k for s in sigs for k, p in s.table() if k > 0 and p > FLOOR_DBM] + [0.0])
    return f * 1.15 if f > 0 else result.settings.fs / 2


def plot_signal_train(result: Result, nets: list[str] | None = None, path: str | None = None):
    import matplotlib.pyplot as plt

    nets = nets or result.graph.nets_in_order()
    fmax = _overview_fmax(result, [result.nets[n] for n in nets])
    fig, axes = plt.subplots(len(nets), 3, figsize=(16, 2.9 * len(nets)), squeeze=False)
    for row, net in zip(axes, nets):
        plot_net(result, net, row, fmax=fmax)
    title = result.graph.netlist.title or "RF system"
    fig.suptitle(f"{title}: signal train", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    if path:
        fig.savefig(path, dpi=110)
    return fig


def plot_digital(result: Result, path: str | None = None):
    """Constellation (or FSK level histogram) and eye diagram for each digital demodulator."""
    import matplotlib.pyplot as plt

    meas = [m for m in result.measurements.values() if m.ok]
    if not meas:
        return None
    fig, axes = plt.subplots(len(meas), 3, figsize=(15, 4.4 * len(meas)), squeeze=False)
    for row, m in zip(axes, meas):
        a0, a1, a2 = row
        t = np.linspace(-1, 1, m.eye.shape[1])
        if np.iscomplexobj(m.ideal) and m.scheme not in ("2fsk", "4fsk", "msk", "gmsk", "gfsk"):
            c = m.constellation
            a0.plot(c.real, c.imag, ".", ms=2, alpha=0.5, color="tab:blue")
            a0.plot(m.ideal.real, m.ideal.imag, "+", ms=12, mew=1.5, color="tab:red")
            lim = 1.3 * max(1.0, float(np.max(np.abs(m.ideal))))
            a0.set_xlim(-lim, lim)
            a0.set_ylim(-lim, lim)
            a0.set_aspect("equal")
            a0.set_xlabel("I")
            a0.set_ylabel("Q")
            a0.set_title(f"{m.refdes} constellation ({m.scheme})")
        else:
            a0.hist(np.real(m.constellation), bins=120, color="tab:blue")
            for lv in np.real(m.ideal):
                a0.axvline(lv, color="tab:red", lw=0.8)
            a0.set_xlabel("frequency at the decision instant (1 = deviation of a long run)")
            a0.set_title(f"{m.refdes} {m.scheme} levels")
        a1.plot(t, m.eye.T, color="tab:blue", lw=0.4, alpha=0.4)
        a1.set_xlabel("time (symbols)")
        a1.set_title("eye, I" if m.eye_q is not None else ("eye" if m.scheme in ("ook", "bpsk") else "frequency eye"))
        if m.eye_q is not None:
            a2.plot(t, m.eye_q.T, color="tab:green", lw=0.4, alpha=0.4)
            a2.set_xlabel("time (symbols)")
            a2.set_title("eye, Q")
        else:
            a2.axis("off")
        for ax in (a1, a2):
            ax.grid(True, alpha=0.3)
        a0.grid(True, alpha=0.3)
        a2.text(0.02, 0.02, m.summary().replace(", ", "\n"), transform=a2.transAxes, fontsize=8,
                va="bottom", family="monospace", bbox=dict(fc="white", ec="0.8", alpha=0.9))
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
