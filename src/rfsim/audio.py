"""Write a net's baseband (audio) signal to a WAV file, or play it."""

from __future__ import annotations

import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal as sps
from scipy.io import wavfile

from .signal import Signal


def baseband(sig: Signal, rate: int = 48000, start: float = 0.0) -> np.ndarray:
    """The ``fc = 0`` part of a signal, resampled to ``rate``."""
    if 0.0 not in sig.comps:
        raise ValueError("signal has no baseband (fc = 0) component to listen to")
    x = sig.comps[0.0].real[int(round(start * sig.fs)):]
    ratio = Fraction(rate / sig.fs).limit_denominator(1000)
    return sps.resample_poly(x, ratio.numerator, ratio.denominator)


def save_wav(sig: Signal, path: str | Path, rate: int = 48000, normalize: bool = True,
             start: float = 0.0) -> Path:
    """Write 16-bit mono WAV. With ``normalize`` the peak is scaled to -1 dBFS,
    after removing the mean."""
    x = baseband(sig, rate, start)
    if normalize:
        x = x - np.mean(x)
        peak = np.max(np.abs(x)) if len(x) else 0.0
        if peak > 0:
            x = x / peak * 10 ** (-1 / 20)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
    path = Path(path)
    wavfile.write(str(path), rate, pcm)
    return path


def play(sig: Signal, rate: int = 48000, start: float = 0.0) -> None:
    """Play a baseband signal: winsound on Windows, else the optional sounddevice package."""
    if sys.platform.startswith("win"):
        import winsound

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            tmp = fh.name
        save_wav(sig, tmp, rate, start=start)
        winsound.PlaySound(tmp, winsound.SND_FILENAME)
        return
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("install the 'sounddevice' package to play audio on this platform") from exc
    x = baseband(sig, rate, start)
    x = x - np.mean(x)
    peak = np.max(np.abs(x)) or 1.0
    sd.play(x / peak * 0.9, rate, blocking=True)
