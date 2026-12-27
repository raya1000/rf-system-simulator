"""Data decoder: recovers the data from a line-coded baseband signal."""

from __future__ import annotations

import numpy as np

from .. import digital as dg
from ..linecode import BIT_ORDERS, CODES, LINE_CODES
from ..linedecode import decode, find_timing, pulse_means, split_level
from ..signal import Signal
from .base import IN, OUT, Block, register
from .digital import upstream
from .encoder import DataEncoder, make_encoder
from .loops import LoopStatus

MIN_BITS = 64  # needed to line the data up with the data sent


@register("data_dec")
class DataDecoder(Block):
    """Decoder for ``data_enc`` signals, direct or through a ``dig_mod`` and ``dig_demod``.

    ``code``, ``bit_rate``, ``line``, ``first_bit`` and ``polarity`` left blank are copied
    from the ``data_enc`` upstream. Pulse timing, the decision level (unless ``threshold``
    sets it) and the start of the code words come from the signal over the whole record.
    ``polarity`` inverted is for signals whose high level is the lower voltage.

    ``out`` carries the data as 0/1 V NRZ, one bit (or one group of a block code) after
    they arrive. The report counts the code violations and, with a ``data_enc`` upstream,
    the bit errors against the data it was given.
    """

    ports = {"in": IN, "out": OUT}
    choices = {"code": CODES, "line": tuple(LINE_CODES), "first_bit": BIT_ORDERS, "polarity": ("normal", "inverted")}
    defaults = {"code": "nrz-l", "bit_rate": 1200.0, "polarity": "normal"}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._buf: list[np.ndarray] = []
        self._full: Signal | None = None
        self._source: DataEncoder | None = None
        self.loop_status: LoopStatus | None = None

    def link(self, graph) -> None:
        """Copy unset parameters from the nearest data_enc upstream and set up the code."""
        self._source = src = upstream(graph, self, DataEncoder)
        if src is not None:
            own = self.has("code") and make_encoder(self).name != src.encoder.name
            self.copy_params(src, ("bit_rate",) if own else ("code", "bit_rate", "line", "first_bit"))
            if not self.has("polarity") and src.num("high") < src.num("low") and src.encoder.line.levels == 2:
                self.element.props["polarity"] = "inverted"
                self.copied_from = src.refdes
        self.encoder = make_encoder(self)
        polarity = self.text("polarity").lower()
        if polarity not in self.choices["polarity"]:
            raise ValueError(f"{self.refdes}: polarity must be normal or inverted")
        self._sign = -1 if polarity == "inverted" else 1
        self.rate = self.num("bit_rate")
        if self.rate <= 0:
            raise ValueError(f"{self.refdes}: bit_rate must be positive")
        self.pulse_rate = self.rate * self.encoder.chips / self.encoder.group
        if self.settings.fs / self.pulse_rate < 2:
            self.warn(f"only {self.settings.fs / self.pulse_rate:.2f} samples per pulse on the line "
                      f"({self.pulse_rate:g} pulses/s); 2 or more needed, 8 or more advised")

    def process(self, inputs):
        s = self.settings
        sig = inputs.get("in")
        have = sig is not None and 0.0 in sig.comps
        self._buf.append(sig.comps[0.0].real.copy() if have else np.zeros(self.n))
        out = Signal(s.fs, self.n, s.z0, self.t0)
        if self.t0 * s.fs + self.n < s.n - 0.5:
            out.add(0.0, np.zeros(self.n))
            return {"out": out}
        x = np.concatenate(self._buf)
        self._buf = []
        data = self._decode(x)
        if len(x) != self.n:
            self._full = Signal(s.fs, len(x), s.z0, 0.0)
            self._full.add(0.0, data)
        out.add(0.0, data[-self.n:])
        return {"out": out}

    def finish(self) -> dict[str, Signal]:
        """Whole-record output when the run used frames."""
        return {"out": self._full} if self._full is not None else {}

    def _pulses(self, v: np.ndarray, use: slice) -> np.ndarray:
        """Pulse values relative to the decision level, or +1, 0, -1 for bipolar."""
        given = self.num("threshold") if self.has("threshold") else None
        if self.encoder.line.levels == 3:
            level = abs(given) if given is not None else split_level(np.abs(v[use]), zero=True)
            return np.where(np.abs(v) > level, np.sign(v), 0)
        return self._sign * (v - (given if given is not None else split_level(v[use])))

    def _decode(self, x: np.ndarray) -> np.ndarray:
        """Data waveform for the record ``x``; sets the status line."""
        fs, enc = self.settings.fs, self.encoder
        out = np.zeros(len(x))
        name = f"{self.refdes} {enc.name} decoder"
        self.loop_status = LoopStatus(f"{name}: nothing decoded")
        sps = fs / self.pulse_rate
        settled = min(int(round(self.settings.settle * fs)), len(x))
        if not np.ptp(x[settled:]) > 0:
            self.warn("the input never changes, so there is nothing to decode")
            return out
        # number pulses from the start of the record, but find the timing after settle
        skip = int(np.ceil(settled / sps))
        first = find_timing(x[int(round(skip * sps)):], sps) + int(round(skip * sps)) - skip * sps
        first = (first + sps / 2) % sps - sps / 2
        v = pulse_means(x, sps, first)
        if len(v) - skip < 2 * enc.chips:
            self.warn("the record is too short to decode after settle")
            return out
        s = self._pulses(v, slice(skip, len(v)))
        # the signal lasts from the first to the last change; before and after it may be idle
        level = np.sign(s)
        changes = skip + 1 + np.flatnonzero(np.diff(level[skip:]))
        use = slice(int(changes[0]), int(changes[-1]) + 1) if len(changes) else slice(skip, len(v))
        got = decode(enc, s, use)

        # a word can be sent on once all of it has arrived
        t0 = (first + (got.start + enc.chips) * sps) / fs
        k = np.floor((np.arange(len(x)) / fs - t0) * self.rate + 1e-6).astype(np.int64)
        on = (k >= 0) & (k < len(got.bits))
        out[on] = got.bits[k[on]]

        # count over whole words, leaving out one at each end, which may be cut or follow idle line
        word = enc.chips
        w0 = max(0, -(-(use.start - got.start) // word)) + 1
        w1 = max(w0, (use.stop - got.start) // word - 1)
        self._report(name, got, w0, w1)
        return out

    def _report(self, name: str, got, w0: int, w1: int) -> None:
        bits = got.bits[w0 * self.encoder.group: w1 * self.encoder.group]
        values, parts = {}, [f"{len(bits)} bits"]
        if got.checks and w1 > w0:
            bad = int(np.count_nonzero(got.bad[w0:w1]))
            values["violations"] = bad
            parts.append(f"{bad} code violations in {w1 - w0} {'code words' if self.encoder.block else 'bits'}")
            if bad > 0.25 * (w1 - w0):
                self.warn(f"{100 * bad / (w1 - w0):.0f} % of the input breaks the rules of {self.encoder.name}; "
                          "check code, line, bit_rate and polarity, or the noise")
        if self._source is None:
            parts.append("no data_enc upstream to count bit errors against")
        elif len(bits) < MIN_BITS:
            parts.append(f"too few bits to count errors (needs {MIN_BITS})")
        else:
            errors = self._errors(bits, w0 * self.encoder.group)
            values["ber"] = errors / len(bits)
            parts.append(f"BER {values['ber']:.3g} ({errors} errors)")
        self.loop_status = LoopStatus(f"{name}: {', '.join(parts)}", values)

    def _errors(self, bits: np.ndarray, first: int) -> int:
        """Bit errors against the data sent, at the delay where the two match best."""
        sent = self._source.bits(first + len(bits)).astype(float)
        dmax = int(min(max(64, len(bits) // 2), 8192))
        d = dg._find_delay(2.0 * bits - 1, 2 * sent - 1, first, dmax, signed=True)
        k = first - d + np.arange(len(bits))
        ok = k >= 0
        return int(np.count_nonzero(bits[ok] != sent[k[ok]]))
