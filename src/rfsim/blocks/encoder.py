"""Data encoder: line codes and block codes for a baseband data signal."""

from __future__ import annotations

import numpy as np

from .. import digital as dg
from ..linecode import BIT_ORDERS, CODES, LINE_CODES, LineEncoder
from ..signal import Signal
from .base import IN, OUT, Block, register
from .digital import DataInput, DigitalModulator
from .loops import LoopStatus


def make_encoder(blk: Block) -> LineEncoder:
    """The code that the parameters of ``blk`` describe."""
    try:
        encoder = LineEncoder(blk.text("code"))
        if encoder.block:
            encoder = LineEncoder(blk.text("code"), blk.text("line"), blk.text("first_bit"))
        return encoder
    except ValueError as e:
        raise ValueError(f"{blk.refdes}: {e}") from None


@register("data_enc")
class DataEncoder(DataInput, Block):
    """Codes data bits into a baseband line signal.

    ``code``: nrz-l, nrz-i, manchester (IEEE 802.3: 1 rises in the middle of the bit),
    diff-manchester, bipolar (AMI), 4b5b or 8b10b. The block codes send their code
    bits with the line code ``line`` (blank: nrz-i for 4b5b, nrz-l for 8b10b), and
    ``first_bit`` says whether the first data bit is the msb or lsb of its group
    (blank: msb for 4b5b, lsb for 8b10b).

    The levels are ``high`` and ``low`` volts; bipolar sends +high, 0 and -high.
    ``bit_rate`` counts data bits. The data are a built-in pattern or come from
    ``in``, as in ``dig_mod``. External data leave one bit (or one group of a block
    code) after they arrive; until then the output is 0 V.
    """

    ports = {"in": IN, "out": OUT}
    choices = {"code": CODES, "line": tuple(LINE_CODES), "first_bit": BIT_ORDERS,
               "data": (*dg.DATA_PATTERNS, dg.EXTERNAL)}
    defaults = {"code": "nrz-l", "bit_rate": 1200.0, "high": 1.0, "low": -1.0, **DataInput.data_defaults}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self.encoder = make_encoder(self)
        rb = self.num("bit_rate")
        if rb <= 0:
            raise ValueError(f"{self.refdes}: bit_rate must be positive")
        self.pulse_rate = rb * self.encoder.chips / self.encoder.group  # pulses per second on the line
        self._start = self.open_data(rb) + (self.encoder.group / rb if self.external() else 0.0)
        if settings.fs / self.pulse_rate < 2:
            self.warn(f"only {settings.fs / self.pulse_rate:.2f} samples per pulse on the line "
                      f"({self.pulse_rate:g} pulses/s); 2 or more needed, 8 or more advised")

        code = self.encoder.name + (f" sent as {self.encoder.line_name}" if self.encoder.block else "")
        # shown in the report and with the parameters: a dig_mod after this block needs the line rate
        self.loop_status = LoopStatus(f"{self.refdes} {code}: {rb:g} bit/s of data, {self.pulse_rate:g} pulses/s on the line")

    def link(self, graph) -> None:
        """A dig_mod reads two levels, so it cannot take a three-level signal."""
        if self.encoder.line.levels == 2:
            return
        for ref, pin in graph.loads.get(self.pin_net("out"), []):
            blk = graph.blocks[ref]
            if isinstance(blk, DataInput) and blk.canonical(pin) not in blk.unused_inputs():
                kind = "dig_mod" if isinstance(blk, DigitalModulator) else "data_enc"
                self.warn(f"the bipolar signal has three levels, but {kind} {ref} reads two: its - pulses count as 0")

    def _levels(self, chips: np.ndarray) -> np.ndarray:
        high = self.num("high")
        if self.encoder.line.levels == 3:
            return high * chips
        return np.where(chips > 0, high, self.num("low"))

    def process(self, inputs):
        s = self.settings
        self.read_data(inputs)
        # times from whole sample numbers, so frames reproduce a single run exactly
        t = (round(self.t0 * s.fs) + np.arange(self.n)) / s.fs
        k = np.floor((t - self._start) * self.pulse_rate + 1e-6).astype(np.int64)
        x = np.zeros(self.n)
        on = k >= 0
        if on.any():
            groups = int(k[-1]) // self.encoder.chips + 1
            x[on] = self._levels(self.encoder.encode(self.bits(groups * self.encoder.group)))[k[on]]
        out = Signal(s.fs, self.n, s.z0, self.t0)
        out.add(0.0, x)
        return {"out": out}
