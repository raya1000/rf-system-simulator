# rf-system-simulator

Python RF system simulator driven by block diagrams from
[schematic-capture](https://github.com/raya1000/schematic-capture). It reads
the `schemcap-circuit` JSON the editor exports, runs behavioral blocks, and
shows every net in the time and frequency domain, plus an RF cascade budget.

Status: viewer phase. A PySide6 results window with a clickable block
diagram, time, spectrum, budget, constellation and eye panes, and re-run on
save (see [Viewer window](#viewer-window)). Before that, digital modulation: PSK, QAM, OOK and FSK-family modulators
with a built-in PRBS data source, a measurement receiver that reports EVM,
frequency offset and BER with constellation and eye plots, a channel block
(path loss, AWGN by Eb/N0, Doppler, multipath, Rayleigh and Rician fading),
and BER sweeps against theory. Earlier phases: AM, DSB, SSB, FM and PM
modulators and demodulators, WAV audio in and out, a direct passband mode,
and the core RF engine: intermodulation, harmonics and LO spurs across all carriers,
causal filters with real settling time, frames, thermal noise from every lossy
block, a frequency planner, and an RF budget with noise density and SNR.

![Signal train of the sample downconverter](docs/simple_rx_signal_train.png)

![Two-tone test: IM3 products 70 dB below the tones](docs/two_tone_amp_signal_train.png)

![FM link: 100 MHz to 10.7 MHz IF, discriminator and audio](docs/fm_link_signal_train.png)

![QPSK link at 145 MHz: constellation and eyes at the receiver](docs/qpsk_link_digital.png)

![BER of QPSK against Eb/N0, with the AWGN theory curve](docs/qpsk_ber_ber.png)

More plots: [GMSK through Rician fading](docs/gmsk_fading_digital.png),
[QPSK link signal train](docs/qpsk_link_signal_train.png), [AM link](docs/am_link_signal_train.png),
[SSB link](docs/ssb_link_signal_train.png),
[sample downconverter in direct passband mode](docs/simple_rx_passband_signal_train.png).

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e .[dev]          # Windows: .venv\Scripts\pip install -e .[dev]
rfsim run examples/simple_rx.json        # prints levels + budget, writes results/*.png
rfsim run examples/simple_rx.json --no-noise --tstop 100m
rfsim run examples/two_tone_amp.json     # two-tone IM3 test on an amplifier
rfsim run examples/fm_link.json --wav AUDIO   # writes results/fm_link_AUDIO.wav
rfsim run examples/ssb_link.json --play AUDIO # listen (winsound on Windows)
rfsim run examples/simple_rx.json --mode passband   # real RF waveform at 1.2 GS/s
rfsim run examples/qpsk_link.json         # also writes results/qpsk_link_digital.png
rfsim ber examples/qpsk_ber.json --set X1.ebn0=0:1:10   # BER table and curve vs theory
pytest
```

### Viewer window

```bash
pip install -e .[viewer]                 # PySide6 + pyqtgraph
rfsim view examples/qpsk_link.json       # Windows: .venv\Scripts\rfsim view examples\qpsk_link.json
rfsim view examples/simple_rx.json --net N004
```

![Viewer: diagram with clickable nets, constellation and eye](docs/viewer_qpsk_link.png)

The viewer is a separate PySide6 window. The block diagram across the top is
laid out automatically from the netlist (sources on the left); click any
wire, block or net-list entry to show that net. Panes:

- **Time**: I, Q and |x| of a carrier (or the baseband waveform), opening on
  the last 2000 samples; zoom out with the mouse wheel for the whole record.
  "RF waveform" rebuilds a few cycles of the real voltage.
- **Spectrum**: every carrier group on the net, and the fine spectrum of the
  chosen one (skipping `settle`).
- **RF budget**: the cascade table. **Constellation and eye**: for each
  `dig_demod`. **Report**: levels, measurements and warnings.

The toolbar overrides `fs`, `tstop`, noise and mode for a run (F5). With
"Re-run on save" on, the viewer simulates again whenever the JSON file
changes, so re-exporting from schematic-capture refreshes it and keeps the
selected net. "Export plots" writes the same PNGs as `rfsim run`.

From schematic-capture, a Simulate command needs one call after it exports
the JSON:

```python
from rfsim.viewer import launch, open_window

launch(json_path)              # viewer in its own process; returns at once
win = open_window(json_path)   # or: a separate window in schemcap's own QApplication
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

from rfsim.audio import save_wav, play
fm = rfsim.run("examples/fm_link.json")
save_wav(fm.signal("AUDIO"), "fm.wav")
play(fm.signal("AUDIO"))

q = rfsim.run("examples/qpsk_link.json")
m = q.measurements["U2"]                  # EVM, MER, BER, frequency offset, eye, constellation
print(m.summary(), m.ber, m.mer_db)

from rfsim.sweep import ber_curve, format_ber
scheme, points = ber_curve("examples/qpsk_ber.json", "X1.ebn0", [0, 2, 4, 6, 8])
print(format_ber("X1.ebn0", points))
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
- **Modulation.** Message (audio) signals live in a net's 0 Hz component, in
  volts. Modulators put a carrier at `fc` with carrier `power` in dBm;
  demodulators take the carrier at `fc` (or the strongest one) and write the
  recovered message back to 0 Hz. SSB uses the phasing method with a Hilbert
  FIR (good from about `f_low` = 100 Hz up). Integrators, phase unwrapping and
  FIR states carry across frames.
- **Direct passband mode.** `mode=passband` raises `fs` so every carrier falls
  in the 0 Hz component, which then holds the real RF waveform. The planner
  picks fs = 2.5 × the highest expected product and a 10 µs record unless you
  set them. Mixers form LO harmonics with Chebyshev polynomials, so levels
  match envelope mode. Use it for short looks at waveshapes and spurs.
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
| `audio_file` | WAV message source | `file` (relative to the diagram), `amplitude` (V peak at full scale), `loop`, `channel` |
| `am_mod` | A (1 + index · m) | `fc`, `power`, `index`, `phase` |
| `dsb_mod` | A · index · m, carrier suppressed | `fc`, `power`, `index` |
| `ssb_mod` | Phasing SSB | `fc`, `power`, `index`, `sideband` (usb, lsb), `f_low` |
| `fm_mod` | FM | `fc`, `power`, `deviation` (Hz per volt) |
| `pm_mod` | PM | `fc`, `power`, `sensitivity` (rad per volt) |
| `envelope_det` | \|envelope\|, keeps DC | `fc`, `gain` |
| `product_det` | Re{envelope · e^(−j·phase)}; BFO offset shifts pitch | `fc` (BFO), `phase`, `gain` |
| `fm_det` | Discriminator | `fc`, `deviation` (Hz per output volt), `gain` |
| `pm_det` | Phase detector | `fc`, `sensitivity`, `gain` |
| `dig_mod` | Digital modulator with built-in data (pin `out`) | `scheme`, `fc`, `power` (average dBm), `symbol_rate`, `pulse`, `alpha`, `span`, `bt`, `h`, `data`, `data_seed`, `phase` |
| `dig_demod` | Measurement receiver (pins `in`, `out`) | `fc` (default: strongest carrier); scheme parameters copied from the `dig_mod` upstream unless set |
| `channel` | Propagation channel (pins `in`, `out`) | `loss`, `ebn0` + `bit_rate` or `cn0`, `freq_offset`, `phase`, `delay`, `paths`, `fading` (none, rayleigh, rician), `doppler`, `k_factor` |

A message source is a `vsin` with `amplitude` in volts. Pin names follow the
schematic-capture symbols: `in` and `out` for most blocks, `in`, `lo`, `out` for
the mixer, `in1`, `in2`, ... `out` for combiners, and `+`, `-` for sources. The
older spellings (`RF`, `LO`, `IF` on the mixer; `1`, `2`, `gnd` on the
attenuator) are still accepted. Yes/no parameters such as `loop` take
`true`/`false` or `1`/`0`.

New blocks subclass `rfsim.blocks.Block`, declare `ports`, and register with
`@register("type_name")`.

## Digital modulation

`dig_mod` schemes: `bpsk`, `qpsk`, `8psk`, `16qam`, `64qam`, `ook` (linear,
Gray coded, `pulse` = `rrc` with roll-off `alpha` and length `span` symbols,
default 0.35 and 16, or `rect`), and `2fsk`, `4fsk`, `msk`, `gmsk`, `gfsk`
(continuous phase, modulation index `h`, `pulse` = `rect` or `gauss` with
`bt`). Defaults: `h` = 1 for 2FSK/4FSK, 0.5 for MSK, GMSK (`bt` 0.3) and GFSK
(`bt` 0.5). The outer tone of an FSK signal sits at h · Rs / 2 (x 3 for 4FSK).
`data` is `prbs7`, `prbs9`, `prbs11`, `prbs15` (default), `prbs20`, `prbs23`,
`prbs31` or `random`. Any ratio of `fs` to `symbol_rate` works; 8 or more
samples per symbol is a good choice.

`dig_demod` behaves like a vector signal analyser with ideal, data-aided
synchronisation: it regenerates the known data, finds timing (Oerder-Meyr),
delay, carrier phase and frequency offset from the record, and has no tracking
loops. PSK, QAM and OOK use a matched filter and coherent decisions; 2FSK and
4FSK use non-coherent tone detection; MSK, GMSK and GFSK use a discriminator
(differential) detector, a few dB worse than coherent. It reports EVM and MER
(linear), deviation (FSK), frequency offset and BER, skipping `settle`. Its
`out` pin carries the recovered bits as 0/1 V NRZ. `rfsim run` saves the
constellation and eye diagrams as `*_digital.png`.

`channel` noise is set by `ebn0` (with `bit_rate`) or `cn0` against the
average received power, and is added even with thermal noise off. With
thermal noise on, the channel's loss also adds kT0 (1 - 1/L), like a pad.
`paths` takes `delay:gain_dB` pairs, for example `0:0, 250u:-6`; each path
gets the carrier phase of its delay and, with `fading`, its own fading.

`rfsim ber diagram.json --set X1.ebn0=0:1:10` reruns the diagram for each
value and prints and plots BER, with the AWGN theory curve when the swept
parameter is `ebn0`. The simulated BER matches theory within statistics for
BPSK, QPSK, 8PSK, 16QAM, 64QAM, OOK and non-coherent 2FSK/4FSK.

## Simulation settings

Put a `.sim` line in the diagram's `directives` field, or pass keyword
arguments / CLI flags:

```
.sim fs=100k tstop=10m noise=1 seed=1 frame=8192 fmax=500M floor=-200 settle=50m mode=envelope
```

`settle` is skipped by the plots' spectra and by `tone_dbm()`, so filter and
Hilbert start-up transients do not smear the spectrum.

Number suffixes: `M` and `Meg` are mega, `m` is milli, `k`, `G`, `u`, `n`, `p`
as usual.

## Known limits (next steps)

- The nonlinearity is memoryless (no AM-PM) and stops at third order; P1dB is
  implied by IP3 rather than read from `op1db`.
- Mixer LO-RF isolation (reverse flow), image noise, and noise at frequencies
  with no carrier on the net are not modeled.
- No PLL, AGC or carrier-recovery loops yet (deferred), and detectors are
  ideal (no diode curve or limiter model).
- Digital receivers synchronise ideally from the known data. There is no
  blind carrier or timing recovery, no coding or framing, and `dig_mod` has
  no external data input yet.
- Channel delays are rounded to whole samples, and a frequency offset is not
  applied in direct passband mode.
- The viewer lays the diagram out itself, because the JSON has no symbol
  positions; it does not edit the diagram.
- The RF budget runs in envelope mode only.
