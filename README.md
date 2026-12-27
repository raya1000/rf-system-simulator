# rf-system-simulator

Python RF system simulator driven by block diagrams from
[schematic-capture](https://github.com/raya1000/schematic-capture). It reads
the `schemcap-circuit` JSON the editor exports, runs behavioral blocks, and
shows every net in the time and frequency domain, plus an RF cascade budget.

What it does so far:

- core RF: intermodulation, harmonics and LO spurs across all carriers, causal
  filters with real settling time, thermal noise from every lossy block, a
  frequency planner, and an RF budget with noise density and SNR;
- AM, DSB, SSB, FM and PM modulators and demodulators, WAV audio in and out,
  and a direct passband mode;
- PSK, QAM, OOK and FSK-family links with channel models, EVM, BER,
  constellation and eye plots, and BER against theory;
- [PLL and AGC loops](#pll-and-agc-loops): carrier tracking, FM demodulation,
  frequency multiplication, Costas carrier recovery, automatic gain control;
- [sweeps](#parameter-sweeps) of any parameter, blocks from measured
  [S-parameters](#s-parameter-blocks), and
  [hierarchical diagrams](#hierarchical-diagrams);
- a PySide6 [viewer window](#viewer-window) with a clickable block diagram.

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
rfsim sweep examples/simple_rx.json       # table, CSV and plot of the diagram's .sweep line
rfsim run examples/receiver.json          # subsystems and S-parameter files
rfsim run examples/pll_fm.json            # PLL as FM demodulator
rfsim run examples/line_codes.json        # the same data in every line code
rfsim run examples/costas_bpsk.json       # BPSK carrier recovery with a Costas loop
rfsim run examples/agc_am.json            # AGC on a fading AM signal
pytest
```

### Single-file copy for sharing

[`dist/rfsim_app.py`](dist/rfsim_app.py) is the whole simulator in one file:
command line, viewer and example diagrams. To share it, send that file. The
other person needs Python 3.11 or later and the libraries:

```bash
python -m pip install numpy scipy matplotlib PySide6 pyqtgraph
python rfsim_app.py examples                  # writes the example diagrams to examples/
python rfsim_app.py examples/receiver.json    # opens the viewer
python rfsim_app.py run examples/receiver.json   # also: sweep, ber
```

Send any S-parameter, WAV or sub-diagram files a diagram uses along with it.
Put the file next to `schemcap_app.py` and Simulate (F9) in schematic-capture
finds it.

The file is generated: change the package, then run
`python tools/build_single_file.py` and commit the result with the change. A
test fails when the committed copy is out of date
(`python tools/build_single_file.py --check` checks it too).

Every build starts with the text in `tools/header.txt`, with the file name,
date and revision filled in. Raise `__version__` and `__date__` in
`src/rfsim/__init__.py` with every delivery; they are the only place to change.
Help > About in the viewer shows both.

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
- **Sweep**: one or two parameters against any measurements, filled in from
  the diagram's `.sweep` line; Stop keeps the points finished so far.

A subsystem is drawn with a double outline. Double-click it to open the
diagram inside, and use "Up a level" to go back; picking an inner net in the
list opens its level by itself.

**Block parameters.** Click a block to see its parameters on the right. Type a
new value and the diagram runs again with it; changed blocks turn yellow, and
the changes also apply to sweeps. Blank values show the default in use, and
greyed names were not used by the last run. The scheme and data pattern of `dig_mod` and
`dig_demod` are picked from lists; left blank, a `dig_demod` shows the value it
takes from the modulator. The files stay as they are until
"Save to schematic", which writes the values to the `.schx` beside the JSON and
to the JSON itself. An open schematic-capture window picks them up.

A change to a block inside a subsystem applies to that copy only: it is saved in
the `params` of the subsystem block in the top diagram.

![Editing a filter inside a subsystem](docs/viewer_edit.png)

The toolbar overrides `fs`, `tstop`, noise and mode for a run (F5). A blank `fs` or
`tstop` box shows the value in use in grey, and its tooltip says where it comes from. With
"Re-run on save" on, the viewer simulates again whenever the JSON file
(or a sub-diagram or S-parameter file it uses) changes, so re-exporting from schematic-capture refreshes it and keeps the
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

from rfsim.sweep import run_sweep, format_sweep, plot_sweep
sw = run_sweep("examples/simple_rx.json", {"AT1.db": [40, 50, 60]}, ["power(N006,10M)", "nf"])
print(format_sweep(sw), sw.column("nf"))
plot_sweep(sw)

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
| `data_enc` | [Data encoder](#data-encoder): line and block codes (pins `in`, `out`) | `code`, `bit_rate`, `line`, `first_bit`, `high`, `low`, `data`, `data_seed`, `threshold`, `data_delay` |
| `data_dec` | [Data decoder](#data-decoder) for `data_enc` signals (pins `in`, `out`) | `code`, `bit_rate`, `line`, `first_bit`, `polarity`: copied from the `data_enc` upstream unless set; `threshold` |
| `dig_mod` | Digital modulator with built-in data or an external data input (pins `in`, `out`) | `scheme`, `fc`, `power` (average dBm), `symbol_rate`, `pulse`, `alpha`, `span`, `bt`, `h`, `data`, `data_seed`, `threshold`, `data_delay`, `phase` |
| `dig_demod` | Measurement receiver (pins `in`, `out`) | `fc` (default: strongest carrier); scheme parameters copied from the `dig_mod` upstream unless set |
| `channel` | Propagation channel (pins `in`, `out`) | `loss`, `ebn0` + `bit_rate` or `cn0`, `freq_offset`, `phase`, `delay`, `paths`, `fading` (none, rayleigh, rician), `doppler`, `k_factor` |
| `pll` | Second-order PLL (pins `in`, `out` = VCO, `ctrl` = tuning voltage) | `fc`, `bw`, `damping`, `detector` (pfd, mixer, bpsk, qpsk), `n`, `r`, `power`, `phase`, `kvco`, `range`, `pn`, `pn_offset` |
| `agc` | Gain control loop (pins `in`, `out`, `ctrl`) | `level`, `attack`, `decay`, `hang`, `max_gain`, `min_gain`, `nf`, `slope` |
| `sparam1` ... `sparam8` | N-port from a Touchstone file (pins `1`, `2`, ..., `gnd`) | `file`, `nf` (active parts without noise data), `inputs` |
| `subsys*`, or any custom symbol with a diagram in `file` | Another diagram | `file`, `params` |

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
`prbs31`, `random` or `external`. Any ratio of `fs` to `symbol_rate` works; 8 or more
samples per symbol is a good choice.

**External data.** With `data` set to `external`, the bits come from the baseband
voltage at the modulator's `in` pin: a `data_enc`, a WAV file, a `vsin` (which gives 1010...), or
the recovered data of a `dig_demod`. A voltage above `threshold` (0.5 V) is a 1. Bits
are read in the middle of each bit period at `symbol_rate` x bits per symbol, first
bit first, so set `symbol_rate` to the data rate divided by the bits per symbol.
Bit 0 starts at `data_delay` seconds. A symbol goes out once all its bits are in, one
symbol later than with built-in data. The run warns when the data change in the middle of
the bits (with the `data_delay` that fixes it) or do not keep step with the bit rate.
A `dig_demod` after the modulator compares with the bits the modulator read, so its
BER covers that link only. With any other `data` the pin is ignored and may stay open.
`examples/repeater.json` sends received QPSK data on as GMSK.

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

## Data encoder

`data_enc` turns data bits into a baseband line signal. The data are a built-in
pattern or come from its `in` pin, with the same `data`, `threshold` and `data_delay`
settings as `dig_mod`. `bit_rate` (default 1200) counts data bits. The pulse rate on the
line follows from the code; the report and the viewer's parameter pane show it.

| `code` | Rule | Pulses per data bit |
|---|---|---|
| `nrz-l` (default) | 1 is high, 0 is low | 1 |
| `nrz-i` | 1 changes the level, 0 keeps it; low before the first bit | 1 |
| `manchester` | IEEE 802.3: 1 is low then high, 0 is high then low | 2 |
| `diff-manchester` | IEEE 802.5: always a change in mid-bit, and one at the start of a 0 only | 2 |
| `bipolar` | AMI: 0 is 0 V, 1 is a + or - pulse in turn, + first | 1 |
| `4b5b` | 4 bits to 5 (FDDI, 100BASE-X data symbols) | 1.25 |
| `8b10b` | 8 bits to 10 with running disparity (IEEE 802.3 D characters), negative at the start | 1.25 |

- **Levels:** `high` and `low` are volts, 1 and -1 by default. Bipolar sends +`high`, 0
  and -`high`. Swap `high` and `low` for the opposite polarity, such as Manchester after
  G. E. Thomas.
- **Block codes:** `line` is the line code for the code bits. Blank means `nrz-i` for 4B/5B
  and `nrz-l` for 8B/10B. `first_bit` says whether the first data bit is the `msb` or
  `lsb` of its group. Blank means `msb` for 4B/5B and `lsb` for 8B/10B.
- **Delay:** external data leave one bit later, or one 4- or 8-bit group later for a block
  code. The output is 0 V until then.
- **Into a modulator:** set the `dig_mod`'s `data` to `external` and its `symbol_rate` to
  the pulse rate divided by its bits per symbol: 4800 bit/s in 4B/5B makes 6000 pulses/s,
  so QPSK needs 3000. The BER of a `dig_demod` then counts code bits, that of a
  `data_dec` after it the original data bits. Bipolar has three
  levels and a `dig_mod` reads two, so the run warns about that pair.

`examples/line_codes.json` shows the same data in all seven codes and
`examples/encoded_link.json` sends 4B/5B data over a QPSK link and decodes them.

## Data decoder

`data_dec` recovers the data from a `data_enc` signal, wired straight to it or through a
`dig_mod` and `dig_demod`. Its `out` pin carries them as 0/1 V NRZ, ready for the `in` pin
of a `dig_mod` or `data_enc`, one bit (or one group of a block code) after they arrive.

- **Settings:** blank ones are copied from the `data_enc` upstream. Without one, set `code`
  and `bit_rate`, and `polarity` = `inverted` if the high level is the lower voltage.
- **Synchronisation:** it does not use the known data. Over the record after `settle` it finds
  the pulse timing (the best of 64 positions), the decision level (or set `threshold`; for bipolar it
  applies to both signs) and the start of the code words, from the position that breaks
  the fewest coding rules. Data that never change can leave the word start ambiguous.
- **Decisions:** each pulse is averaged over its length, the matched filter for square
  pulses. The Manchester codes compare the two halves of a bit. A block code word that is not
  in the table is decoded as the nearest one that is.
- **Results:** the report and the parameter pane show the BER of the original data against
  what the encoder was given, and the code violations: a bit without its mid-bit change
  (Manchester), two pulses of the same sign in a row (bipolar), a word that is not in the
  table, or for 8B/10B wrong disparity. The NRZ codes have no rule to break. Use `ber(U5)` in a
  sweep to plot the decoded BER.


## PLL and AGC loops

![Costas loop, PLL FM demodulator and AGC](docs/loops.png)

Each loop is one block, because feedback within one sample cannot pass between
blocks. A PLL drawn from separate detector, filter and VCO blocks does not
simulate: use the `pll` block.

**`pll`** has `out` (the VCO) and `ctrl` (VCO offset in Hz divided by `kvco`).

- *Track a carrier:* leave `n` and `r` at 1. `out` at the default 7 dBm can drive
  a mixer's LO, which puts the carrier at 0 Hz.
- *Demodulate FM:* use `ctrl`, with `kvco` as Hz per volt and `bw` well above the
  message bandwidth.
- *Multiply a frequency:* the VCO runs at `fc * n / r`. `pn` at `pn_offset` is the
  free-running VCO's phase noise, falling 20 dB per decade; the loop removes it
  inside `bw`.
- *Recover a suppressed carrier:* `detector` `bpsk` or `qpsk` makes a Costas loop.
  It can settle in 2 or 4 phases, as in hardware, so the data may come out
  inverted or rotated.

`bw` is the one-sided loop noise bandwidth; keep `fs` at 20 times `bw` or more.
The `pfd` detector locks from any offset within `range`; `mixer` has a sine
characteristic and pulls in slowly from offsets much larger than `bw`. The `pfd`
follows every cycle of its input's phase, so choose `mixer` for signals near the
noise. The reported phase error is between input and VCO, so it includes the
input's own noise and modulation.

**`agc`** holds its output at `level`, the average power of everything on the
net. `attack` and `decay` are loop time constants. With `attack` much shorter
than `decay`, the gain follows the peaks of a modulated signal, and the average
settles a few dB below `level`. `ctrl` is the gain in dB times `slope`.

The report gives each loop's lock time, VCO offset and phase error, or gain
range. In the viewer, click the block to see the same line.

![Costas loop in the viewer: tuning voltage while it locks](docs/viewer_loops.png)

## Parameter sweeps

```bash
rfsim sweep rx.json --set AT1.db=0:5:40 --measure "power(N006,10M),nf"
rfsim sweep rx.json --set V1.power=-60:2:0 --set A1.gain=10,20 --measure "power(OUT,10M)"
rfsim sweep rx.json --set X1.type=Butterworth,Chebyshev,Bessel --measure gain
```

Values are `start:step:stop` or a list; words work for parameters such as a
filter `type`. The first parameter is the x axis and an optional second one
gives a family of curves. Results are printed and saved as `*_sweep.csv` and
`*_sweep.png`. A diagram can carry its own sweep in `directives`:

```
.sweep AT1.db=0:5:40 A1.gain=10,20 measure=power(N006,10M),nf
```

| Measurement | Meaning |
| --- | --- |
| `power(NET)` | Average power of the strongest carrier on the net, with the noise in its envelope bandwidth |
| `power(NET, F)` | The single spectral line at F |
| `freq(NET)` | Frequency of the strongest carrier |
| `gain`, `nf`, `iip3`, `oip3`, `snr` | RF budget totals (`snr` in 1 Hz); add `(NET)` to choose where the path ends |
| `ber`, `evm`, `mer`, `offset` | Digital receiver; add `(REF)` to choose one. `ber` also takes a `data_dec` |
| `lock`, `phase_error`, `pull` | PLL lock time (s), phase error (degrees rms), VCO offset (Hz) |
| `agc_gain` | Mean AGC gain after `settle` |

`power(NET)` follows whichever carrier is strongest, so give the frequency if
leakage could overtake the wanted signal. Every point uses the same noise seed.

## S-parameter blocks

`sparam2` and its relatives read Touchstone version 1 and 2.0 files (MA, DB or
RI), relative to the diagram's folder. Connections are matched, as everywhere
in the simulator: the output is S21 times the input, and S11 and S22 have no
effect. Data taken in another impedance are converted to 50 Ω first.

- Ports driven by another block are inputs and the rest are outputs, so a
  three-port file works as a splitter or a combiner. `inputs=1,3` overrides it.
- Phase is interpolated with the bulk delay taken out, so coarse data on a long
  cable stay accurate. Outside the file's range the end values are held, with a
  warning.
- Detail inside the envelope bandwidth, such as a crystal filter measured every
  100 Hz, becomes a filter with real settling time.
- Passive parts add the noise of their loss. Active parts use the file's noise
  parameters, or `nf`.
- There is no distortion in S-parameters; follow the block with an `rf_amp` of
  0 dB gain and the right `oip3` to add it.

## Hierarchical diagrams

A subsystem block stands for another diagram, named in `file` (`if_strip.json`,
or `if_strip.schx`, which means the JSON exported from it).

- **Pins join nets of the same name.** Label the sub-diagram's nets `in`, `out`,
  `lo` to match the block's pins. Custom symbols with other pin names work too.
- **Inner names get a prefix**: `U1.A1`, `U1.N002`. Use them in sweeps
  (`U1.A1.gain`), in measurements and in the viewer. Nesting has no limit.
- **`params` changes one instance**: `A1.gain=20 X1.f0=10.7M`.
- **Test sources**: a source on an input net inside the sub-diagram is left out
  when the outer diagram drives that pin, so the sub-diagram also runs alone.
- Only the top diagram's `.sim` and `.sweep` lines are used.

`examples/receiver.json` uses `front_end.json` once and `if_strip.json` twice.
Its S-parameter files are synthetic (`tools/make_receiver_example.py`).

![Selectivity of the receiver example, swept in the viewer](docs/viewer_sweep.png)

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
- PLLs run in envelope mode only and have no reference spurs, divider noise or
  extra loop poles. Loops cannot be drawn from separate blocks.
- Detectors are ideal (no diode curve or limiter model).
- `dig_demod` synchronises ideally from the known data. A `pll` can recover the
  carrier, but there is no blind timing recovery, no error correction or framing.
- `data_enc` and `data_dec` handle data only: no idle, start or K
  (comma) symbols of 4B/5B and 8B/10B, and no zero substitution (HDB3, B8ZS).
- Channel delays are rounded to whole samples, and a frequency offset is not
  applied in direct passband mode.
- The viewer lays the diagram out itself, because the JSON has no symbol
  positions; it edits parameters, not parts or wiring.
- The RF budget runs in envelope mode only.
- S-parameter blocks are matched and one-way: mismatch ripple and reverse
  transmission are not modeled.
