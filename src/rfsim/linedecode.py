"""Line signal back to data bits: the reverse of :mod:`rfsim.linecode`.

Nothing here knows the data sent. Pulse timing, decision levels and the start of
each code word are found from the signal itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linecode import TABLE_4B5B, TABLE_8B10B, LineEncoder

# ---------------------------------------------------------------- pulses

TIMING_STEPS = 64  # candidate pulse positions per pulse period


def pulse_means(x: np.ndarray, sps: float, first: float) -> np.ndarray:
    """Mean of ``x`` over each whole pulse of ``sps`` samples, from sample position ``first`` on.

    Each sample is held for one period, so any ``sps`` and ``first`` work. The mean is the
    matched filter for rectangular pulses in white noise.
    """
    area = np.concatenate([[0.0], np.cumsum(x)])
    n = int(np.floor((len(x) - first) / sps + 1e-6))
    edges = np.clip(first + np.arange(max(n, 0) + 1) * sps, 0, len(x))
    return np.diff(np.interp(edges, np.arange(len(area)), area)) / sps


def find_timing(x: np.ndarray, sps: float) -> float:
    """Position of a pulse edge in ``x``, in samples from -sps/2 to sps/2.

    Pulse means vary most when they do not straddle two pulses.
    """
    offsets = np.arange(TIMING_STEPS) / TIMING_STEPS * sps
    spread = np.array([np.var(pulse_means(x, sps, d)) for d in offsets])
    if not spread.max() > 0:
        return 0.0
    # a constant stretch leaves several equal positions: take the one nearest to 0
    offsets = np.where(offsets >= sps / 2, offsets - sps, offsets)
    best = np.flatnonzero(spread >= spread.max() * (1 - 1e-9))
    return float(offsets[best[np.argmin(np.abs(offsets[best]))]])


def split_level(v: np.ndarray, zero: bool = False) -> float:
    """Decision level half way between the high and the low values in ``v``.

    ``zero``: ``v`` holds magnitudes whose low value is known to be 0. Noise raises the
    mean of small magnitudes, so that mean would set the level too high.
    """
    level = v.max() / 2 if zero else (v.max() + v.min()) / 2
    for _ in range(20):
        high = v > level
        if high.all() or not high.any():
            break
        new = (v[high].mean() + (0.0 if zero else v[~high].mean())) / 2
        if new == level:
            break
        level = new
    return float(level)


# ---------------------------------------------------------------- block codes

@dataclass(frozen=True)
class _WordTable:
    value: np.ndarray  # code word -> data value; for a word outside the code, that of the nearest word
    valid: np.ndarray


def _word_table(*tables: np.ndarray) -> _WordTable:
    size = tables[0].shape[1]
    weights = 1 << np.arange(size - 1, -1, -1)
    words = np.concatenate([t.astype(np.int64) @ weights for t in tables])
    values = np.concatenate([np.arange(len(t)) for t in tables])
    ones = np.array([bin(i).count("1") for i in range(1 << size)])
    distance = ones[np.arange(1 << size)[:, None] ^ words[None, :]]
    return _WordTable(values[np.argmin(distance, axis=1)], distance.min(axis=1) == 0)


_WORDS = {"4b5b": _word_table(TABLE_4B5B), "8b10b": _word_table(*TABLE_8B10B)}


def _same_sign_twice(signs: np.ndarray, first: int) -> np.ndarray:
    """Marks the nonzero entries that have the same sign as the nonzero entry before them,
    from entry ``first`` on. Entries before it may be no signal at all, so none is compared with them."""
    bad = np.zeros(len(signs), dtype=bool)
    at = first + np.flatnonzero(signs[first:])
    bad[at[1:]] = signs[at[1:]] == signs[at[:-1]]
    return bad


@dataclass
class Decoded:
    """``bits`` with the pulse at which bit 0 starts, and the rule violations.

    ``bad`` has one entry per word: a block code's word, else a bit. ``checks`` is False for
    the NRZ codes, which have no rule that could be broken.
    """

    bits: np.ndarray
    start: int
    bad: np.ndarray
    checks: bool


def _decode_line(name: str, s: np.ndarray, start: int, begin: int) -> tuple[np.ndarray, np.ndarray]:
    """Bits and violations of a line code. ``s`` holds pulse values relative to the decision
    level (for bipolar: +1, 0, -1); the first bit begins at pulse ``start`` and the signal at pulse ``begin``."""
    if name == "bipolar":
        return (s != 0).astype(np.uint8), _same_sign_twice(s, begin)
    if name == "nrz-l":
        return (s > 0).astype(np.uint8), np.zeros(len(s), dtype=bool)
    if name == "nrz-i":
        high = s > 0
        return (high != np.concatenate([[False], high[:-1]])).astype(np.uint8), np.zeros(len(s), dtype=bool)
    pairs = s[start: start + (len(s) - start) // 2 * 2].reshape(-1, 2)
    bad = (pairs[:, 0] > 0) == (pairs[:, 1] > 0)
    falls = pairs[:, 0] > pairs[:, 1]  # comparing the halves is better in noise than two decisions
    if name == "manchester":
        return (~falls).astype(np.uint8), bad
    return (falls != np.concatenate([[True], falls[:-1]])).astype(np.uint8), bad


def _decode_block(encoder: LineEncoder, code: np.ndarray, start: int, begin: int) -> tuple[np.ndarray, np.ndarray]:
    """Data bits and violations of code bits. The first word begins at bit ``start``, the signal at ``begin``."""
    block, table = encoder.block, _WORDS[encoder.name]
    words = code[start: start + (len(code) - start) // block.size * block.size].reshape(-1, block.size)
    index = words.astype(np.int64) @ (1 << np.arange(block.size - 1, -1, -1))
    bad = ~table.valid[index]
    if encoder.name == "8b10b":  # words with more ones and with more zeros take turns
        first = max(0, -((start - begin) // block.size))  # first word that is all signal
        bad |= _same_sign_twice(np.sign(words.sum(axis=1, dtype=np.int64) - block.size // 2), first)
    shifts = np.arange(block.group)
    if encoder.first_bit == "msb":
        shifts = shifts[::-1]
    return ((table.value[index][:, None] >> shifts) & 1).astype(np.uint8).ravel(), bad


def _best_start(count: int, attempt, use: slice, size: int):
    """The word start 0..count-1 with the fewest violations in ``use``; the earliest of equals."""
    results = [attempt(k) for k in range(count)]
    scores = [int(np.count_nonzero(bad[max(0, use.start - k) // size: max(1, (use.stop - k) // size)]))
              for k, (_, bad) in enumerate(results)]
    k = int(np.argmin(scores))
    return k, *results[k]


def decode(encoder: LineEncoder, s: np.ndarray, use: slice) -> Decoded:
    """Decode pulse values ``s`` (see ``_decode_line``). ``use`` is the range of pulses that
    carry the signal; the word start is chosen from these."""
    line, chips = encoder.line_name, encoder.line.chips
    start, bits, bad = _best_start(chips, lambda k: _decode_line(line, s, k, use.start), use, chips)
    checks = line not in ("nrz-l", "nrz-i")
    if encoder.block:
        size = encoder.block.size
        inner = slice(use.start // chips, use.stop // chips)
        code = bits
        k, bits, bad = _best_start(size, lambda k: _decode_block(encoder, code, k, inner.start), inner, size)
        start, checks = start + k * chips, True
    return Decoded(bits, start, bad, checks)
