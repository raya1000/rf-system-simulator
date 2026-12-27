"""Digital modulation DSP: data, constellations, pulses, waveform synthesis,
measurement receivers and textbook error rates.

Times are in symbol periods unless noted. Waveforms are synthesised by
evaluating the pulse at each output sample, so any ratio of sample rate to
symbol rate works and a frame of samples depends only on its absolute times
(frames give the same result as one long record).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps
from scipy.interpolate import CubicSpline
from scipy.special import erfc

# ---------------------------------------------------------------- data

# ITU-T O.150 style generators: x^a + x^b + 1
PRBS_TAPS = {7: (7, 6), 9: (9, 5), 11: (11, 9), 15: (15, 14), 20: (20, 3), 23: (23, 18), 31: (31, 28)}
DATA_PATTERNS = (*(f"prbs{k}" for k in PRBS_TAPS), "random")
EXTERNAL = "external"  # data taken from the modulator's input pin instead of a built-in pattern
_BIT_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _prbs(order: int, n: int) -> np.ndarray:
    a, b = PRBS_TAPS[order]
    out = np.ones(n + a, dtype=np.uint8)  # register starts all ones
    k = a
    while k < n + a:
        m = min(b, n + a - k)  # b[k] = b[k-a] ^ b[k-b]; b is the shorter tap, so m bits at once
        out[k:k + m] = out[k - a:k - a + m] ^ out[k - b:k - b + m]
        k += m
    return out[a:]


def data_bits(kind: str, n: int, seed: int = 1) -> np.ndarray:
    """First ``n`` bits of a data source: ``prbs7`` ... ``prbs31`` or ``random``."""
    kind = kind.lower().strip()
    key = (kind, seed)
    have = _BIT_CACHE.get(key)
    if have is not None and len(have) >= n:
        return have[:n]
    size = max(n, 2 * len(have) if have is not None else 4096)
    if kind == "random":
        bits = np.random.default_rng(seed).integers(0, 2, size, dtype=np.uint8)
    elif kind.startswith("prbs") and kind[4:].isdigit() and int(kind[4:]) in PRBS_TAPS:
        bits = _prbs(int(kind[4:]), size)
    else:
        raise ValueError(f"unknown data source {kind!r}; use random or prbs"
                         + "/".join(str(k) for k in PRBS_TAPS))
    _BIT_CACHE[key] = bits
    return bits[:n]


def gray(i):
    return i ^ (i >> 1)


# ---------------------------------------------------------------- schemes

@dataclass(frozen=True)
class Scheme:
    name: str
    kind: str  # "linear" or "fsk"
    bits: int  # bits per symbol
    points: np.ndarray = field(repr=False)  # constellation or FSK levels, indexed by bit label
    power: int = 1  # P-th power that strips the modulation (carrier recovery)

    @property
    def m(self) -> int:
        return 1 << self.bits


def _psk(m: int, offset: float = 0.0) -> np.ndarray:
    pts = np.zeros(m, dtype=complex)
    for p in range(m):
        pts[gray(p)] = np.exp(1j * (2 * np.pi * p / m + offset))
    return pts


def _qam(m: int) -> np.ndarray:
    side = int(round(math.sqrt(m)))
    k = side.bit_length() - 1
    levels = 2 * np.arange(side) - (side - 1)
    pts = np.zeros(m, dtype=complex)
    for i in range(side):
        for q in range(side):
            pts[(gray(i) << k) | gray(q)] = levels[i] + 1j * levels[q]
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def _levels(m: int) -> np.ndarray:
    pts = np.zeros(m)
    for i in range(m):
        pts[gray(i)] = 2 * i - (m - 1)
    return pts


SCHEMES = {
    "bpsk": Scheme("bpsk", "linear", 1, np.array([-1.0, 1.0], dtype=complex), 2),
    "qpsk": Scheme("qpsk", "linear", 2, _psk(4, np.pi / 4), 4),
    "8psk": Scheme("8psk", "linear", 3, _psk(8), 8),
    "16qam": Scheme("16qam", "linear", 4, _qam(16), 4),
    "64qam": Scheme("64qam", "linear", 6, _qam(64), 4),
    "ook": Scheme("ook", "linear", 1, np.array([0.0, np.sqrt(2.0)], dtype=complex), 1),
    "2fsk": Scheme("2fsk", "fsk", 1, _levels(2)),
    "4fsk": Scheme("4fsk", "fsk", 2, _levels(4)),
    "msk": Scheme("msk", "fsk", 1, _levels(2)),
    "gmsk": Scheme("gmsk", "fsk", 1, _levels(2)),
    "gfsk": Scheme("gfsk", "fsk", 1, _levels(2)),
}

# per-scheme defaults for the shaping parameters
SCHEME_DEFAULTS = {
    "bpsk": {"pulse": "rrc"}, "qpsk": {"pulse": "rrc"}, "8psk": {"pulse": "rrc"},
    "16qam": {"pulse": "rrc"}, "64qam": {"pulse": "rrc"}, "ook": {"pulse": "rrc"},
    "2fsk": {"pulse": "rect", "h": 1.0}, "4fsk": {"pulse": "rect", "h": 1.0},
    "msk": {"pulse": "rect", "h": 0.5},
    "gmsk": {"pulse": "gauss", "h": 0.5, "bt": 0.3},
    "gfsk": {"pulse": "gauss", "h": 0.5, "bt": 0.5},
}


def scheme(name: str) -> Scheme:
    key = name.lower().strip().replace("-", "")
    if key not in SCHEMES:
        raise ValueError(f"unknown scheme {name!r}; use one of {', '.join(SCHEMES)}")
    return SCHEMES[key]


def bits_to_labels(bits: np.ndarray, k: int) -> np.ndarray:
    n = len(bits) // k
    b = bits[: n * k].reshape(n, k).astype(np.int64)
    return b @ (1 << np.arange(k - 1, -1, -1))


def labels_to_bits(labels: np.ndarray, k: int) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    return ((labels[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)


# ---------------------------------------------------------------- pulses

def rrc(tau: np.ndarray, alpha: float) -> np.ndarray:
    """Root-raised-cosine pulse, time in symbols (unit energy per symbol)."""
    tau = np.asarray(tau, dtype=float)
    out = np.empty_like(tau)
    a = max(alpha, 1e-9)
    zero = np.abs(tau) < 1e-9
    sing = np.abs(np.abs(tau) - 1 / (4 * a)) < 1e-6  # use the limit; the formula is 0/0 there
    rest = ~(zero | sing)
    t = tau[rest]
    out[rest] = (np.sin(np.pi * t * (1 - a)) + 4 * a * t * np.cos(np.pi * t * (1 + a))) / (
        np.pi * t * (1 - (4 * a * t) ** 2))
    out[zero] = 1 - a + 4 * a / np.pi
    out[sing] = a / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * a)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * a)))
    return out


def rect(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    return ((tau >= -0.5) & (tau < 0.5)).astype(float)


def _gauss_q_table(bt: float, half: float, n: int = 4001):
    """Phase pulse q(tau) = integral of the Gaussian frequency pulse, q(-half)=0, q(half)=1/2."""
    tau = np.linspace(-half, half, n)
    c = 2 * np.pi * bt / math.sqrt(math.log(2))
    qf = lambda x: 0.5 * erfc(x / math.sqrt(2))  # noqa: E731
    g = 0.5 * (qf(c * (tau - 0.5)) - qf(c * (tau + 0.5)))
    q = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(tau))])
    return tau, 0.5 * q / q[-1]


@dataclass
class Shaping:
    """Pulse shaping for one scheme: ``pulse`` rrc/rect (linear) or rect/gauss (FSK)."""

    sch: Scheme
    pulse: str = "rrc"
    alpha: float = 0.35
    span: int = 16
    bt: float = 0.3
    h: float = 1.0

    def __post_init__(self):
        self.pulse = self.pulse.lower()
        ok = ("rrc", "rect") if self.sch.kind == "linear" else ("rect", "gauss")
        if self.pulse not in ok:
            raise ValueError(f"{self.sch.name}: pulse must be one of {', '.join(ok)}, or blank for the usual one")
        self.half = 0.5 if self.pulse == "rect" else self.span / 2  # pulse half-width, symbols
        if self.pulse == "gauss":
            self._qtab = _gauss_q_table(self.bt, self.half)

    def p(self, tau):
        return rrc(tau, self.alpha) if self.pulse == "rrc" else rect(tau)

    def q(self, tau):
        if self.pulse == "rect":
            return np.clip(np.asarray(tau) + 0.5, 0.0, 1.0) / 2
        tt, qq = self._qtab
        return np.interp(tau, tt, qq, left=0.0, right=0.5)


class Synthesizer:
    """Complex envelope of a symbol stream at arbitrary absolute times.

    Symbol k's pulse is centred at ``(k + half) / Rs`` so the waveform starts
    cleanly at t = 0. Linear schemes: sum a_k p(t). FSK schemes: phase
    2 pi h sum a_k q(t), frequency deviation a_k h Rs / 2 per symbol.
    """

    def __init__(self, shaping: Shaping, symbol_rate: float, symbols):
        self.sh = shaping
        self.rs = symbol_rate
        self.symbols = symbols  # callable: kmax -> symbols 0..kmax
        self.scale = 1.0
        if shaping.sch.kind == "linear":
            rng = np.random.default_rng(12345)
            pts = shaping.sch.points[rng.integers(0, shaping.sch.m, 4096)]
            u = np.arange(400 * 16, 3600 * 16) / 16
            x = self._linear(u, lambda kmax: pts[: kmax + 1])
            self.scale = 1 / np.sqrt(np.mean(np.abs(x) ** 2))

    def _taps(self, u):
        fl = np.floor(u).astype(np.int64)
        j = np.arange(int(math.ceil(2 * self.sh.half)) + 1)
        k = fl[:, None] - j[None, :]
        tau = u[:, None] - k - self.sh.half
        return fl, k, tau

    def _linear(self, u, symbols):
        fl, k, tau = self._taps(u)
        if fl.max(initial=-1) < 0:
            return np.zeros(len(u), dtype=complex)
        a = symbols(int(fl.max()))
        valid = k >= 0
        ak = np.where(valid, a[np.clip(k, 0, None)], 0)
        return np.sum(ak * self.sh.p(tau), axis=1)

    def envelope(self, t: np.ndarray) -> np.ndarray:
        u = np.asarray(t, dtype=float) * self.rs
        if self.sh.sch.kind == "linear":
            return self.scale * self._linear(u, self.symbols)
        fl, k, tau = self._taps(u)
        if fl.max(initial=-1) < 0:
            return np.ones(len(u), dtype=complex)
        a = np.real(self.symbols(int(fl.max())))
        csum = np.concatenate([[0.0], np.cumsum(a)])
        done = np.clip(fl - (k.shape[1] - 1), 0, None)  # symbols before the window are complete
        phase = np.pi * self.sh.h * csum[done]
        valid = k >= 0
        ak = np.where(valid, a[np.clip(k, 0, None)], 0.0)
        phase = phase + 2 * np.pi * self.sh.h * np.sum(ak * self.sh.q(tau), axis=1)
        return np.exp(1j * np.mod(phase, 2 * np.pi))


def symbol_source(sch: Scheme, data: str, seed: int):
    def symbols(kmax: int) -> np.ndarray:
        bits = data_bits(data, (kmax + 1) * sch.bits, seed)
        return sch.points[bits_to_labels(bits, sch.bits)]

    def labels(kmax: int) -> np.ndarray:
        return bits_to_labels(data_bits(data, (kmax + 1) * sch.bits, seed), sch.bits)

    return symbols, labels


class BitSampler:
    """Reads bits from a data waveform, once in the middle of each bit period.

    Bit n lasts from ``delay + n / rate`` to ``delay + (n + 1) / rate`` and is 1 when the
    waveform is above ``threshold``. Feed it consecutive pieces of the waveform.
    """

    def __init__(self, fs: float, rate: float, delay: float = 0.0, threshold: float = 0.5):
        self.fs, self.rate, self.delay, self.threshold = fs, rate, delay, threshold
        self._bits = np.zeros(0, dtype=np.uint8)
        self._last = None  # level of the last sample, to see a change between pieces
        self._edges = 0
        self._edge_sum = 0j  # unit vectors at the changes' positions within a bit period

    def feed(self, first: int, x: np.ndarray) -> None:
        """Take in ``x``, whose first value is sample number ``first``."""
        high = np.asarray(x) > self.threshold
        if not len(high):
            return
        end = first + len(high)
        n = np.arange(len(self._bits), int(max(0.0, (end / self.fs - self.delay) * self.rate)) + 2)
        at = np.floor((self.delay + (n + 0.5) / self.rate) * self.fs + 1e-6).astype(np.int64)
        at = at[at < end]
        self._bits = np.concatenate([self._bits, high[at - first].astype(np.uint8)])
        before = high[0] if self._last is None else self._last
        changed = first + np.flatnonzero(high != np.concatenate([[before], high[:-1]]))
        self._last = high[-1]
        self._edges += len(changed)
        self._edge_sum += np.sum(np.exp(2j * np.pi * (changed / self.fs - self.delay) * self.rate))

    def bits(self, n: int) -> np.ndarray:
        """The first ``n`` bits; those not received yet are 0."""
        b = self._bits[:n]
        return b if len(b) == n else np.concatenate([b, np.zeros(n - len(b), dtype=np.uint8)])

    def problem(self) -> str:
        """Why the bits may have been misread, judged from where the waveform changes, or ""."""
        if self._edges < 8:
            return "" if self._edges else f"the data input never crosses {self.threshold:g} V, so every bit is the same"
        mean = self._edge_sum / self._edges
        if abs(mean) < 0.3:
            return (f"the data input does not change in step with the {self.rate:g} bit/s read from it "
                    "(symbol_rate x bits per symbol); check the data rate")
        late = np.angle(mean) / (2 * np.pi)
        if abs(late) > 0.3:
            return (f"the data input changes near the middle of the bits, where it is read; "
                    f"set data_delay to about {self.delay + (late % 1) / self.rate:.3g} s")
        return ""


# ---------------------------------------------------------------- receiver

@dataclass
class Measurement:
    """What a digital demodulator measured over the record."""

    refdes: str
    scheme: str
    symbol_rate: float
    bits_per_symbol: int
    symbols: int = 0
    bits: int = 0
    errors: int = 0
    evm_pct: float = float("nan")
    freq_offset_hz: float = 0.0
    delay_symbols: int = 0
    timing_s: float = 0.0
    deviation_hz: float = float("nan")  # FSK: measured peak deviation for the outer level
    constellation: np.ndarray = field(default=None, repr=False)  # normalised received symbols
    ideal: np.ndarray = field(default=None, repr=False)  # constellation points or levels
    eye: np.ndarray = field(default=None, repr=False)  # traces x samples, 2 symbols wide
    eye_q: np.ndarray = field(default=None, repr=False)
    ok: bool = True
    note: str = ""

    @property
    def ber(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")

    @property
    def mer_db(self) -> float:
        return -20 * math.log10(self.evm_pct / 100) if self.evm_pct and self.evm_pct > 0 else float("inf")

    def summary(self) -> str:
        if not self.ok:
            return f"{self.refdes} {self.scheme}: {self.note}"
        parts = [f"{self.refdes} {self.scheme} at {self.symbol_rate:g} sym/s: {self.symbols} symbols"]
        if not math.isnan(self.evm_pct):
            parts.append(f"EVM {self.evm_pct:.2f} % (MER {self.mer_db:.1f} dB)")
        if not math.isnan(self.deviation_hz):
            parts.append(f"deviation {self.deviation_hz:.1f} Hz")
        parts.append(f"frequency offset {self.freq_offset_hz:+.2f} Hz")
        parts.append(f"BER {self.ber:.3g} ({self.errors} errors in {self.bits} bits)")
        return ", ".join(parts)


def _spline(x: np.ndarray, lo: int, hi: int):
    idx = np.arange(lo, hi)
    re, im = CubicSpline(idx, x[lo:hi].real), CubicSpline(idx, x[lo:hi].imag)
    return lambda n: re(n) + 1j * im(n)


def _om_timing(x: np.ndarray, n0: int, n1: int, sps_: float) -> float:
    """Oerder-Meyr: sample offset (0..sps) where |x|^2 peaks, from its symbol-rate line."""
    n = np.arange(n0, n1)
    line = np.sum(np.abs(x[n0:n1]) ** 2 * np.exp(-2j * np.pi * n / sps_))
    return (-np.angle(line) / (2 * np.pi) * sps_) % sps_


def _find_delay(y: np.ndarray, ref: np.ndarray, k_first: int, dmax: int, block: int = 64,
                signed: bool = False) -> int:
    """Symbol delay d maximising the block-wise non-coherent correlation of y_k with ref_{k-d}.

    ``ref`` holds reference symbols 0..k_first+len(y)-1. Non-coherent summing over
    blocks tolerates a residual frequency offset. ``signed`` is for real values of known sign
    (FSK deviations), so inverted data do not count as a match. Among PRBS repeats the smallest
    delay within 5 % of the best is taken."""
    K = len(y)
    b = np.zeros(K + dmax, dtype=complex)  # b[m] = ref[k_first - dmax + m]
    lo = k_first - dmax
    src = np.arange(max(lo, 0), k_first + K)
    b[src - lo] = ref[src]
    metric = np.zeros(dmax + 1)
    for s in range(0, K - block + 1, block):
        z = sps.correlate(b[s:s + block + dmax], y[s:s + block], mode="valid", method="fft")
        metric += z.real if signed else np.abs(z)  # z[L] pairs y with ref delayed by d = dmax - L
    metric = metric[::-1]
    return int(np.flatnonzero(metric >= 0.95 * metric.max())[0])


def _phase_fit(e: np.ndarray, k: np.ndarray, block: int = 32):
    """Frequency (cycles/symbol) and phase from the unwrapped phase of block sums of e."""
    nb = len(e) // block
    if nb < 2:
        return 0.0, float(np.angle(np.sum(e)))
    sums = e[: nb * block].reshape(nb, block).sum(axis=1)
    centres = k[: nb * block].reshape(nb, block).mean(axis=1)
    ph = np.unwrap(np.angle(sums))
    slope, icpt = np.polyfit(centres, ph, 1)
    return slope / (2 * np.pi), icpt


def _eye(fn, n_k: np.ndarray, sps_: float, corr: np.ndarray, traces: int = 200, pts: int = 64):
    sel = np.linspace(0, len(n_k) - 1, min(traces, len(n_k))).astype(int)
    off = np.linspace(-1, 1, pts) * sps_
    grid = n_k[sel, None] + off[None, :]
    return fn(grid.ravel()).reshape(grid.shape) * corr[sel, None]


def _mf_taps(sh: Shaping, sps_: float) -> np.ndarray:
    half = int(math.floor(sh.half * sps_))
    tau = (np.arange(-half, half + 1)) / sps_
    h = sh.p(tau) if sh.pulse == "rrc" else (np.abs(tau) < 0.5).astype(float)
    return h / np.sum(np.abs(h))


def receive(z: np.ndarray, fs: float, rs: float, sh: Shaping, ref_labels, start: int,
            refdes: str = "") -> tuple[Measurement, np.ndarray]:
    """Measure a record of complex envelope ``z`` (relative to the nominal carrier).

    Data-aided ideal receiver: matched filter, Oerder-Meyr timing, P-th power
    coarse frequency, correlation with the regenerated data for delay, phase
    and residual frequency. Returns the measurement and the recovered data as
    an NRZ waveform (0/1 V) at ``fs``.
    """
    sch = sh.sch
    meas = Measurement(refdes, sch.name, rs, sch.bits)
    sps_ = fs / rs
    nz = len(z)
    data_out = np.zeros(nz)
    if sps_ < 2:
        meas.ok, meas.note = False, f"fs/symbol rate = {sps_:.2f}; needs at least 2 samples per symbol (4+ advised)"
        return meas, data_out
    margin = int(math.ceil((2 * sh.half + 3) * sps_))
    n0, n1 = start + margin, nz - margin
    if n1 - n0 < 40 * sps_:
        meas.ok, meas.note = False, "record too short after settle; needs at least ~40 symbols"
        return meas, data_out

    if sch.kind == "linear":
        h = _mf_taps(sh, sps_)
        c = len(h) // 2
        x = sps.fftconvolve(z, h)[c:c + nz]
    else:
        # pre-detection low-pass covering the deviation plus half the symbol rate
        cut = (sh.h / 2 * float(np.max(np.abs(sch.points))) + 0.5) * rs
        zf = z
        if cut < 0.45 * fs:
            taps = sps.firwin(int(8 * sps_) | 1, cut, fs=fs)
            zf = sps.fftconvolve(z, taps)[len(taps) // 2: len(taps) // 2 + nz]
        inst = np.angle(zf[1:] * np.conj(zf[:-1])) * fs / (2 * np.pi)
        inst = np.concatenate([[inst[0] if len(inst) else 0.0], inst])
        foff = float(np.mean(inst[n0:n1]))
        z = z * np.exp(-2j * np.pi * foff * np.arange(nz) / fs)
        L = max(1, int(round(sps_)))
        unit = sh.h * rs / 2
        x = (np.convolve(inst - foff, np.ones(L) / L)[:nz]) / unit  # frequency, averaged over one symbol
        meas.freq_offset_hz = foff

    tau0 = _om_timing(x, n0, n1, sps_)
    k_first = int(math.ceil((n0 - tau0) / sps_))
    k_last = int(math.floor((n1 - tau0) / sps_))
    ks = np.arange(k_first, k_last + 1)
    n_k = tau0 + ks * sps_
    fn = _spline(x, max(0, n0 - margin // 2), min(nz, n1 + margin // 2))
    y = fn(n_k)
    K = len(y)
    dmax = int(min(max(64, K // 2), 8192))
    refs = ref_labels(k_last)
    a_all = sch.points[refs]

    if sch.kind == "linear":
        P = sch.power
        nfft = 1 << int(math.ceil(math.log2(8 * K)))
        spec = np.abs(np.fft.fft(y ** P, nfft))
        nu = np.fft.fftfreq(nfft)[int(np.argmax(spec))] / P
        y = y * np.exp(-2j * np.pi * nu * ks)
    else:
        nu = 0.0
        y = y.real.astype(complex)
    d = _find_delay(y, a_all, k_first, dmax, signed=sch.kind == "fsk")
    j = ks - d
    ok = j >= 0
    a = np.where(ok, a_all[np.clip(j, 0, None)], 0)
    if np.all(a[ok] == a[ok][0]) and (sch.kind == "fsk" or a[ok][0] == 0):  # external data may do this
        meas.ok, meas.note = False, "the data never change, so there is no modulation to measure"
        return meas, data_out

    if sch.kind == "linear":
        use = ok & (np.abs(a) > 0)
        nu2, ph0 = _phase_fit(y[use] * np.conj(a[use]), ks[use].astype(float))
        rot = np.exp(-1j * (2 * np.pi * nu2 * ks + ph0))
        y = y * rot
        g = np.sum(y[use] * np.conj(a[use])) / np.sum(np.abs(a[use]) ** 2)
        zk = y / g
        meas.freq_offset_hz = (nu + nu2) * rs
        corr = np.exp(-2j * np.pi * nu * ks) * rot / g
        dist = np.abs(zk[:, None] - sch.points[None, :]) ** 2
        dec = np.argmin(dist, axis=1)
        meas.evm_pct = 100 * float(np.sqrt(np.mean(np.abs(zk[ok] - a[ok]) ** 2) / np.mean(np.abs(a[ok]) ** 2)))
        meas.eye = _eye(fn, n_k, sps_, corr)
        if np.any(np.abs(sch.points.imag) > 1e-9):
            meas.eye_q = meas.eye.imag
        meas.eye = meas.eye.real
    else:
        # y_k = sum_i g_i a_(k+i) + c over neighbours i = -2..2 (Gaussian pulses spread
        # each symbol): c is the carrier offset left after removing the mean frequency
        # (data are not balanced over a short record); sum(g) scales the deviation
        ar = np.concatenate([np.zeros(2), a.real, np.zeros(2)])
        cols = [ar[2 + i: 2 + i + K][ok] for i in range(-2, 3)]
        A = np.vstack(cols + [np.ones(int(ok.sum()))]).T
        sol = np.linalg.lstsq(A, y[ok].real, rcond=None)[0]
        g, c = float(np.sum(sol[:5])), float(sol[-1])  # g: response to a long run of one symbol
        unit = sh.h * rs / 2
        meas.freq_offset_hz += c * unit
        z = z * np.exp(-2j * np.pi * c * unit * np.arange(nz) / fs)
        y = y - c
        fn0 = fn
        fn = lambda n: fn0(n) - c  # noqa: E731
        zk = y.real / g if g else y.real
        meas.deviation_hz = g * unit * float(np.max(np.abs(sch.points)))
        if sch.name in ("2fsk", "4fsk"):
            dec = _noncoherent_fsk(z, n_k, sps_, sch, unit / fs)
        else:
            dec = np.argmin(np.abs(y.real[:, None] - sch.points.real[None, :]), axis=1)
        meas.eye = _eye(fn, n_k, sps_, np.ones(K) / g).real

    bits_rx = labels_to_bits(dec[ok], sch.bits)
    bits_tx = labels_to_bits(refs[j[ok]], sch.bits)
    meas.symbols = int(ok.sum())
    meas.bits = int(bits_rx.size)
    meas.errors = int(np.count_nonzero(bits_rx != bits_tx))
    meas.delay_symbols = d
    meas.timing_s = tau0 / fs
    meas.constellation = zk[ok][-2000:]
    meas.ideal = sch.points

    # recovered data, NRZ at the bit rate, aligned to the symbol decisions
    nn = np.arange(nz)
    s = (nn - tau0) / sps_ + 0.5
    kk = np.floor(s).astype(np.int64)
    inside = (kk >= ks[0]) & (kk <= ks[-1])
    bit_i = np.minimum((s - kk) * sch.bits, sch.bits - 1).astype(np.int64)
    dec_bits = labels_to_bits(dec, sch.bits)
    rows = np.clip(kk - ks[0], 0, len(ks) - 1)
    data_out[inside] = dec_bits[rows[inside], bit_i[inside]]
    data_out[inside & ~ok[rows]] = 0.0
    return meas, data_out


def _noncoherent_fsk(z, n_k, sps_, sch, unit_cycles):
    """Pick the tone with the most energy over each symbol (the symbol ends at n_k)."""
    L = max(1, int(round(sps_)))
    starts = np.round(n_k - sps_).astype(np.int64) + 1
    idx = np.clip(starts[:, None] + np.arange(L)[None, :], 0, len(z) - 1)
    seg = z[idx]
    tones = sch.points.real * unit_cycles  # cycles per sample
    lo = np.exp(-2j * np.pi * np.arange(L)[:, None] * tones[None, :])  # L x M
    return np.argmax(np.abs(seg @ lo), axis=1)


# ---------------------------------------------------------------- theory

def qfunc(x):
    return 0.5 * erfc(np.asarray(x, dtype=float) / math.sqrt(2))


def ber_theory(name: str, ebn0_db) -> np.ndarray | None:
    """Textbook bit error rate in AWGN (Gray coding, ideal synchronisation).

    PSK/QAM/OOK: coherent detection. 2FSK/4FSK: non-coherent orthogonal
    detection (needs h = 1). None for schemes without a simple closed form
    (MSK, GMSK, GFSK with discriminator detection)."""
    g = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    name = name.lower()
    if name in ("bpsk", "qpsk"):
        return qfunc(np.sqrt(2 * g))
    if name == "8psk":
        k = 3
        return (2 / k) * qfunc(np.sqrt(2 * k * g) * math.sin(math.pi / 8))
    if name in ("16qam", "64qam"):
        m = 16 if name == "16qam" else 64
        k = int(math.log2(m))
        return (4 / k) * (1 - 1 / math.sqrt(m)) * qfunc(np.sqrt(3 * k * g / (m - 1)))
    if name == "ook":
        return qfunc(np.sqrt(g))
    if name in ("2fsk", "4fsk"):
        m = 2 if name == "2fsk" else 4
        k = int(math.log2(m))
        es = k * g
        ps = sum((-1) ** (n + 1) * math.comb(m - 1, n) / (n + 1) * np.exp(-n / (n + 1) * es) for n in range(1, m))
        return ps * (m / 2) / (m - 1)
    return None
