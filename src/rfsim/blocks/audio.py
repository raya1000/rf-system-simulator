from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal as sps
from scipy.io import wavfile

from ..signal import Signal
from .base import OUT, REF, Block, register


def read_wav(path: str | Path, fs: float, channel: int = 0) -> np.ndarray:
    """Read a WAV file as floats in [-1, 1] and resample it to ``fs``."""
    rate, data = wavfile.read(str(path))
    data = np.asarray(data)
    if data.ndim > 1:
        data = data[:, min(channel, data.shape[1] - 1)]
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(float) / max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max)
    else:
        data = data.astype(float)
    if rate != fs:
        ratio = Fraction(fs / rate).limit_denominator(1000)
        data = sps.resample_poly(data, ratio.numerator, ratio.denominator)
    return data


@register("audio_file")
class AudioFileSource(Block):
    """Message source from a WAV file. ``file`` is relative to the diagram's folder.

    ``amplitude`` is the volts peak for digital full scale (default 1). With
    ``loop`` = 1 (default) the file repeats; otherwise it is followed by silence."""

    ports = {"+": OUT, "-": REF, "out": OUT}
    defaults = {"amplitude": 1.0, "loop": 1, "channel": 0}

    def __init__(self, element, settings):
        super().__init__(element, settings)
        self._data = None
        self._pos = 0

    def process(self, inputs):
        s = self.settings
        if self._data is None:
            path = Path(self.text("file"))
            if not path.is_absolute():
                path = Path(s.base_dir or ".") / path
            self._data = read_wav(path, s.fs, int(self.num("channel"))) * self.num("amplitude")
        d = self._data
        if self.num("loop") and len(d):
            idx = (self._pos + np.arange(self.n)) % len(d)
            x = d[idx]
        else:
            x = np.zeros(self.n)
            seg = d[self._pos: self._pos + self.n]
            x[: len(seg)] = seg
        self._pos += self.n
        out = Signal(s.fs, self.n, s.z0, self.t0)
        out.add(0.0, x)
        pins = [p.name for p in self.element.pins if self.pin_role(p.name) == OUT]
        return {pins[0]: out}
