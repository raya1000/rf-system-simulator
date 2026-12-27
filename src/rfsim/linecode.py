"""Line codes and block codes: data bits to the levels sent on a line.

Block codes turn a group of data bits into a longer group of code bits. A line
code turns bits into pulses ("chips"): one per bit, or two for the Manchester codes.
Chips are 1 (high), 0 (low), and for the bipolar code +1, 0 and -1.

Every function takes the bits from the start of the message, so the result for the
first bits does not depend on how many follow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- line codes


def _toggles(bits: np.ndarray) -> np.ndarray:
    """0/1 state after each bit, starting from 0 and changing at every 1."""
    return (np.cumsum(bits, dtype=np.int64) & 1).astype(np.int8)


def nrz_l(bits: np.ndarray) -> np.ndarray:
    """High for 1, low for 0."""
    return bits.astype(np.int8)


def nrz_i(bits: np.ndarray) -> np.ndarray:
    """A change of level for 1, none for 0. The line is low before the first bit."""
    return _toggles(bits)


def manchester(bits: np.ndarray) -> np.ndarray:
    """IEEE 802.3: 1 is low then high, 0 is high then low."""
    b = bits.astype(np.int8)
    return np.stack([1 - b, b], axis=1).ravel()


def diff_manchester(bits: np.ndarray) -> np.ndarray:
    """IEEE 802.5: a change in the middle of every bit, and one at the start of a 0 only.
    The line is low before the first bit."""
    first = 1 - _toggles(bits)
    return np.stack([first, 1 - first], axis=1).ravel()


def bipolar(bits: np.ndarray) -> np.ndarray:
    """Alternate mark inversion: 0 is zero volts, 1 is + and - in turn, + first."""
    b = bits.astype(np.int8)
    return b * (2 * _toggles(bits) - 1)


@dataclass(frozen=True)
class LineCode:
    encode: object  # bits -> chips
    chips: int = 1  # per bit
    levels: int = 2


LINE_CODES = {
    "nrz-l": LineCode(nrz_l),
    "nrz-i": LineCode(nrz_i),
    "manchester": LineCode(manchester, chips=2),
    "diff-manchester": LineCode(diff_manchester, chips=2),
    "bipolar": LineCode(bipolar, levels=3),
}

# ---------------------------------------------------------------- 4B/5B

# FDDI and 100BASE-X data symbols for 0...F, first code bit on the left
_4B5B = ("11110 01001 10100 10101 01010 01011 01110 01111 "
         "10010 10011 10110 10111 11010 11011 11100 11101").split()


def _table(words) -> np.ndarray:
    return np.array([[int(c) for c in w] for w in words], dtype=np.uint8)


TABLE_4B5B = _table(_4B5B)


def encode_4b5b(values: np.ndarray) -> np.ndarray:
    return TABLE_4B5B[values].ravel()


# ---------------------------------------------------------------- 8B/10B

# IEEE 802.3 clause 36 (Widmer and Franaszek) data characters D.x.y, for negative running
# disparity. abcdei for x = EDCBA, fghj for y = HGF; bit a is sent first.
_5B6B = ("100111 011101 101101 110001 110101 101001 011001 111000 "
         "111001 100101 010101 110100 001101 101100 011100 010111 "
         "011011 100011 010011 110010 001011 101010 011010 111010 "
         "110011 100110 010110 110110 001110 101110 011110 101011").split()
_3B4B = "1011 1001 0101 1100 1101 1010 0110 1110".split()
_D7_ALTERNATE = "0111"  # D.x.A7, which avoids five equal bits in a row
_A7_NEGATIVE, _A7_POSITIVE = (17, 18, 20), (11, 13, 14)  # x that use it, by running disparity


def _inverse(word: str) -> str:
    return word.translate(str.maketrans("01", "10"))


def _8b10b_tables() -> tuple[np.ndarray, np.ndarray]:
    """Code words [disparity positive?][byte], and whether a byte flips the disparity."""
    words, flips = [[], []], []
    for positive in (0, 1):
        for byte in range(256):
            x, y = byte & 31, byte >> 5
            six = _5B6B[x]
            # unbalanced words, and D.7 and D.x.3, have an inverse for positive disparity
            if positive and (six.count("1") != 3 or x == 7):
                six = _inverse(six)
            now = positive ^ (six.count("1") != 3)
            four = _3B4B[y]
            if y == 7 and x in (_A7_POSITIVE if now else _A7_NEGATIVE):
                four = _D7_ALTERNATE
            if now and (four.count("1") != 2 or y == 3):
                four = _inverse(four)
            words[positive].append(six + four)
            if not positive:
                flips.append((six + four).count("1") != 5)
    return np.stack([_table(w) for w in words]), np.array(flips, dtype=np.int64)


TABLE_8B10B, _FLIPS = _8b10b_tables()


def encode_8b10b(values: np.ndarray) -> np.ndarray:
    """Code bits of data bytes. The running disparity starts negative."""
    flips = _FLIPS[values]
    before = (np.cumsum(flips) - flips) & 1
    return TABLE_8B10B[before, values].ravel()


@dataclass(frozen=True)
class BlockCode:
    encode: object  # group values -> code bits
    group: int  # data bits per group
    size: int  # code bits per group
    line: str  # line code it is normally sent with
    first_bit: str  # which bit of a group is normally sent first


BLOCK_CODES = {
    "4b5b": BlockCode(encode_4b5b, 4, 5, "nrz-i", "msb"),
    "8b10b": BlockCode(encode_8b10b, 8, 10, "nrz-l", "lsb"),
}
CODES = (*LINE_CODES, *BLOCK_CODES)
BIT_ORDERS = ("msb", "lsb")


class LineEncoder:
    """Data bits to chips with one of ``CODES``.

    For a block code, ``line`` is the line code its bits are sent with and ``first_bit``
    says whether the first data bit is the most (``msb``) or least significant of its group.
    """

    def __init__(self, code: str, line: str = "", first_bit: str = ""):
        self.name = code = self._pick("code", code, CODES)
        self.block = BLOCK_CODES.get(code)
        if self.block:
            self.line_name = self._pick("line", line or self.block.line, LINE_CODES)
            self.first_bit = self._pick("first_bit", first_bit or self.block.first_bit, BIT_ORDERS)
        else:
            self.line_name = code
        self.line = LINE_CODES[self.line_name]
        self.group = self.block.group if self.block else 1  # data bits coded together
        self.chips = (self.block.size if self.block else 1) * self.line.chips  # per group

    @staticmethod
    def _pick(name, value, options):
        key = value.strip().lower().replace("/", "").replace("_", "-")
        if key not in options:
            raise ValueError(f"unknown {name} {value!r}; use one of {', '.join(options)}")
        return key

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """Chips for the whole groups in ``bits``."""
        bits = np.asarray(bits, dtype=np.uint8)
        if self.block:
            groups = bits[: len(bits) // self.group * self.group].reshape(-1, self.group)
            weights = 1 << np.arange(self.group)
            if self.first_bit == "msb":
                weights = weights[::-1]
            bits = self.block.encode(groups.astype(np.int64) @ weights)
        return self.line.encode(bits)
