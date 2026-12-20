# rf-system-simulator

Python RF system simulator driven by block diagrams from
[schematic-capture](https://github.com/raya1000/schematic-capture). It reads
the `schemcap-circuit` JSON the editor exports, runs behavioral blocks, and
shows every net in the time and frequency domain, plus an RF cascade budget.

Status: core RF phase. Intermodulation, harmonics and LO spurs across all
carriers, causal filters with real settling time, a frame-based engine, thermal
noise from every lossy block, a frequency planner, and an RF budget with noise
density and SNR.

![Signal train of the sample downconverter](docs/simple_rx_signal_train.png)

![Two-tone test: IM3 products 70 dB below the tones](docs/two_tone_amp_signal_train.png)

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e .[dev]          # Windows: .venv\Scripts\pip install -e .[dev]
rfsim run examples/simple_rx.json        # prints levels + budget, writes results/*.png
rfsim run examples/simple_rx.json --no-noise --tstop 100m
rfsim run examples/two_tone_amp.json     # two-tone IM3 test on an amplifier
pytest
```

From Python:

```python
import rfsim
from rfsim.budget import cascade, format_cascade
from rfsim.plots import plot_signal_train, plot_net

res = rfsim.run("examples/simple_rx.json", noise=True)
print(res.report())
print(format_cascade(cascade(res)))
print(res.tone_dbm("N006", 10e6))        # power of one spectral line, dBm
plot_signal_train(res)
plot_net(res, "N006")
```

## How it works

- **Signal model: multi-carrier complex envelope.** Each net holds a set of
  carriers, each with a complex envelope sampled at `fs` (default 100 kHz).
  The real voltage is `v(t) = Re{ Σ x_k(t) e^(j2π f_k t) }`, in volts peak,
  referred to 50 Ω. This suits carriers of 1 to 150 MHz with 5 Hz to 10 kHz of
  modulation: a 1 s record is 100,000 samples per carrier.
- **Carrier merging.** Carriers closer than 0.4·fs share one envelope, and
  everything below 0.4·fs is one real baseband component. Closely spaced tones
  (a two-tone test, a signal and its sidebands) therefore intermodulate inside
  one envelope exactly.
- **Nonlinearity.** Amplifiers and the mixer RF port use a memoryless
  polynomial (`a1 v + a2 v² + a3 v³`) built from IP3 and, if given, IP2. It is
  expanded across every carrier on the net, so harmonics and products such as
  2f1 − f2 or f1 + f2 between widely spaced carriers are created. Inputs are
  clamped at the cubic's peak so the output saturates instead of folding back.
- **Mixer.** Hard-limited LO; `lo_order` 3, 5, ... adds the LO's odd
  harmonics at 1/n, giving spurs at f_RF ± n·f_LO.
- **Filters.** Each carrier's response H(fc + f) becomes a causal FIR, long
  enough for the slowest pole to decay 120 dB, applied by overlap-save with
  state kept between frames. Narrow (Hz-wide) filters show real settling time.
  Filters that settle within a few samples are applied directly per frame.
- **Frames.** `frame=N` runs the record in blocks of N samples with block
  state carried across; results are identical to a single frame.
- **Noise.** With noise on, sources add kT0 over the envelope bandwidth, active
  blocks add input-referred (F − 1)·kT0·fs, and passive filters and pads add
  kT0(1 − |H|²), so the floor never drops below kT0.
- **Planner.** Sets the highest carrier kept (`fmax`) from the source
  frequencies and the harmonic orders in the chain, drops nonlinear products
  below `floor` (default −200 dBm), and notes sources that share an envelope.
- **Graph.** Pin roles come from each block class (`in`, `out`, `lo`, `ref`).
  Ground pins are dropped, nets are checked for missing or double drivers, and
  blocks run in topological order.
- **Budget.** Walks the main path from the output back to a source (LO ports
  are side branches), picks the wanted mixer product, and reports per-stage
  and cumulative gain, NF (Friis), IIP3, output noise density and SNR in 1 Hz.

## Blocks

| JSON `type` | Model | Parameters used |
| --- | --- | --- |
| `vsin` | CW source | `power` (dBm, preferred) or `amplitude` (V peak), `freq`, `phase`, `offset` |
| `attenuator` | Matched pad | `db` (NF = loss) |
| `bpf`, `lpf`, `hpf`, `bsf` | Analog prototype, causal per carrier | `f0`, `bw`, `order`, `type` (Butterworth, Chebyshev, Bessel, elliptic), `ripple`, `stopband` |
| `mixer` | Switching mixer, hard-limited LO | `gain`, `nf`, `iip3`, `iip2`, `plo` (drive warning), `lo_if`, `rf_if`, `lo_order` |
| `rf_amp` | Gain with polynomial nonlinearity | `gain`, `nf`, `oip3`, `oip2` |
| `combiner` | Sums every `in*` pin | `loss` (dB per input, default 0) |

`combiner` needs a symbol in schematic-capture (pins `in1`, `in2`, ..., `out`).

New blocks subclass `rfsim.blocks.Block`, declare `ports`, and register with
`@register("type_name")`.

## Simulation settings

Put a `.sim` line in the diagram's `directives` field, or pass keyword
arguments / CLI flags:

```
.sim fs=100k tstop=10m noise=1 seed=1 frame=8192 fmax=500M floor=-200
```

Number suffixes: `M` and `Meg` are mega, `m` is milli, `k`, `G`, `u`, `n`, `p`
as usual.

## Known limits (next steps)

- The nonlinearity is memoryless (no AM-PM) and stops at third order; P1dB is
  implied by IP3 rather than read from `op1db`.
- Mixer LO-RF isolation (reverse flow), image noise, and noise at frequencies
  with no carrier on the net are not modeled.
- No modulation blocks yet (AM/FM/SSB, digital), no direct-passband mode, no
  PySide6 viewer. These follow the roadmap in the architecture proposal.
