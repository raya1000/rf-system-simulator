"""RF cascade budget along the main signal path.

The path runs from a source to an output net through input ports only (LO
ports are side branches). At each mixer the wanted product is the sum or the
difference frequency, whichever is stronger at the end of the chain. Stage
gains are measured from the simulation at the tracked frequency; NF and IIP3
come from block parameters (passive loss counts as NF). Cascade NF uses
Friis, cascade IIP3 the usual 1/IIP3 sum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .blocks import IN, LO
from .engine import Result
from .units import KT0


@dataclass
class Stage:
    refdes: str
    f_out: float
    p_out_dbm: float
    gain_db: float
    nf_db: float
    iip3_dbm: float
    cum_gain_db: float
    cum_nf_db: float
    cum_iip3_dbm: float

    @property
    def noise_dbm_hz(self) -> float:
        """Output noise density with a kT0 source: -174 dBm/Hz + cumulative NF + gain."""
        return 10 * math.log10(KT0) + 30 + self.cum_nf_db + self.cum_gain_db

    @property
    def snr_db_hz(self) -> float:
        """Signal to noise in a 1 Hz bandwidth (subtract 10 log10(B) for bandwidth B)."""
        return self.p_out_dbm - self.noise_dbm_hz


def _path_to(result: Result, net: str) -> list[tuple[str, str, str]]:
    """Walk back from ``net`` to a source: list of (refdes, in_net, out_net)."""
    g = result.graph
    path = []
    while net in g.driver:
        ref, _ = g.driver[net]
        blk = g.blocks[ref]
        in_nets = [p.net for p in blk.element.pins if blk.pin_role(p.name) == IN and p.net != g.netlist.ground]
        path.append((ref, in_nets[0] if in_nets else "", net))
        if not in_nets or hasattr(blk, "frequencies"):  # a source or modulator starts the RF chain
            break
        net = in_nets[0]
    return list(reversed(path))


def _lo_freq(result: Result, ref: str) -> float | None:
    g = result.graph
    blk = g.blocks[ref]
    for p in blk.element.pins:
        if blk.pin_role(p.name) == LO and p.net in result.nets:
            return result.nets[p.net].strongest()
    return None


def cascade(result: Result, output_net: str | None = None) -> list[Stage]:
    g = result.graph
    if output_net is None:
        from .blocks.modulation import Demodulator

        demods = [b for r, b in g.blocks.items() if isinstance(b, Demodulator) and r in g.order]
        if demods:
            # the RF chain ends at the first demodulator's input
            first = min(demods, key=lambda b: g.order.index(b.refdes))
            output_net = next(p.net for p in first.element.pins if first.pin_role(p.name) == IN)
        else:
            outs = g.output_nets()
            if not outs:
                return []
            output_net = outs[-1]
    path = _path_to(result, output_net)
    while path:
        ref, _, net = path[0]
        blk = g.blocks[ref]
        if not blk.regenerates or (len(path) > 1 and not g.is_aux(net)):
            break
        # the diagram ends at a PLL or uses it as a detector: show the chain that feeds it
        path = _path_to(result, next(p.net for p in blk.element.pins if blk.pin_role(p.name) == IN))
    if not path:
        return []

    # frequency candidates along the path
    src_sig = result.nets[path[0][2]]
    candidates = [[src_sig.strongest()]]
    for ref, _, _ in path[1:]:
        f_lo = _lo_freq(result, ref)
        nxt = []
        for c in candidates:
            f = c[-1]
            if f_lo is not None:
                nxt.append(c + [f + f_lo])
                nxt.append(c + [abs(f - f_lo)])
            else:
                nxt.append(c + [f])
        candidates = nxt
    final = result.nets[path[-1][2]]
    freqs = max(candidates, key=lambda c: final.power_w(c[-1]))

    stages: list[Stage] = []
    cum_g_lin = 1.0
    cum_f_lin = 1.0
    inv_ip3 = 0.0  # 1/W, referred to the cascade input
    for i, (ref, in_net, out_net) in enumerate(path):
        p_out = result.nets[out_net].power_dbm(freqs[i])
        blk = g.blocks[ref]
        if i == 0:
            stages.append(Stage(ref, freqs[i], p_out, 0.0, 0.0, math.inf, 0.0, 0.0, math.inf))
            continue
        p_in = result.nets[in_net].power_dbm(freqs[i - 1])
        gain = p_out - p_in
        if hasattr(blk, "budget_gain_db"):  # e.g. a channel whose added noise would read as gain
            gain = blk.budget_gain_db()
            p_out = p_in + gain
        if not math.isfinite(gain):
            break
        # a passive filter's NF is its loss; use the measured loss, which accounts for
        # signals sitting off the carrier key (SSB, wide modulation)
        nf = max(0.0, -gain) if blk.passive else blk.nf_db(freqs[i - 1])
        ip3 = blk.iip3_dbm()
        f_lin = 10 ** (nf / 10)
        cum_f_lin += (f_lin - 1) / cum_g_lin
        if math.isfinite(ip3):
            inv_ip3 += cum_g_lin / (10 ** ((ip3 - 30) / 10))
        cum_g_lin *= 10 ** (gain / 10)
        cum_ip3 = 10 * math.log10(1 / inv_ip3) + 30 if inv_ip3 > 0 else math.inf
        stages.append(Stage(ref, freqs[i], p_out, gain, nf, ip3,
                            10 * math.log10(cum_g_lin), 10 * math.log10(cum_f_lin), cum_ip3))
    return stages


def format_cascade(stages: list[Stage]) -> str:
    head = f"{'Stage':<6} {'f out MHz':>12} {'Pout dBm':>9} {'Gain dB':>8} {'NF dB':>7} {'IIP3 dBm':>9} " \
           f"{'Cum G':>7} {'Cum NF':>7} {'Cum IIP3':>9} {'N dBm/Hz':>9} {'SNR 1Hz':>8}"
    rows = [head]
    for s in stages:
        rows.append(f"{s.refdes:<6} {s.f_out / 1e6:12.6f} {s.p_out_dbm:9.2f} {s.gain_db:8.2f} {s.nf_db:7.2f} "
                    f"{s.iip3_dbm:9.2f} {s.cum_gain_db:7.2f} {s.cum_nf_db:7.2f} {s.cum_iip3_dbm:9.2f} "
                    f"{s.noise_dbm_hz:9.2f} {s.snr_db_hz:8.2f}")
    return "\n".join(rows)
