# rf-system-simulator

Python RF system simulator driven by block diagrams from
[schematic-capture](https://github.com/raya1000/schematic-capture). It reads
the `schemcap-circuit` JSON the editor exports, runs behavioral blocks, and
shows every net in the time and frequency domain, plus an RF cascade budget.

This is the first prototype (the "spike" in the architecture proposal). It runs
the sample downconverter end to end.

![Signal train of the sample downconverter](docs/simple_rx_signal_train.png)

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e .[dev]          # Windows: .venv\Scripts\pip install -e .[dev]
rfsim run examples/simple_rx.json        # prints levels + budget, writes results/*.png
rfsim run examples/simple_rx.json --no-noise --tstop 100m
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
plot_signal_train(res)
plot_net(res, "N006")
```

## How it works

- **Signal model: multi-carrier complex envelope.** Each net holds a set of
  carriers, each with a complex envelope sampled at `fs` (default 100 kHz).
  The real voltage is `v(t) = Re{ Σ x_k(t) e^(j2π f_k t) }`, in volts peak,
  referred to 50 Ω. This suits carriers of 1 to 150 MHz with 5 Hz to 10 kHz of
  modulation: a 1 s record is 100,000 samples per carrier.
- **Graph.** Pin roles come from each block class (`in`, `out`, `lo`, `ref`).
  Ground pins are dropped, nets are checked for missing or double drivers, and
  blocks run in topological order.
- **Noise.** With noise on, sources add kT0 over the envelope bandwidth and
  each block adds input-referred (F − 1)·kT0·fs to every carrier.
- **Budget.** Walks the main path from the output back to a source (LO ports
  are side branches), picks the wanted mixer product, and reports per-stage
  and cumulative gain, NF (Friis) and IIP3.

## Blocks in this prototype

| JSON `type` | Model | Parameters used |
| --- | --- | --- |
| `vsin` | CW source | `power` (dBm, preferred) or `amplitude` (V peak), `freq`, `phase`, `offset` |
| `attenuator` | Matched pad | `db` (NF = loss) |
| `bpf`, `lpf`, `hpf`, `bsf` | Analog prototype applied per carrier | `f0`, `bw`, `order`, `type` (Butterworth, Chebyshev, Bessel, elliptic), `ripple` |
| `mixer` | Switching mixer, hard-limited LO | `gain`, `nf`, `iip3`, `plo` (drive warning), `lo_if`, `rf_if` |
| `rf_amp` | Gain with cubic compression from OIP3 | `gain`, `nf`, `oip3` |

New blocks subclass `rfsim.blocks.Block`, declare `ports`, and register with
`@register("type_name")`.

## Simulation settings

Put a `.sim` line in the diagram's `directives` field, or pass keyword
arguments / CLI flags:

```
.sim fs=100k tstop=10m noise=1 seed=1
```

Number suffixes: `M` and `Meg` are mega, `m` is milli, `k`, `G`, `u`, `n`, `p`
as usual.

## Known limits (next steps)

- Compression is applied per carrier, so intermodulation between separate
  carriers (two-tone IM3) is not produced yet.
- Filter noise from passive loss, mixer LO-RF isolation (reverse flow), image
  noise, and noise at frequencies with no carrier are not modeled yet.
- Filters are applied by FFT over the record, which is exact for steady-state
  CW; transient start-up needs the frame-based engine.
- No modulation blocks yet (AM/FM/SSB, digital), no direct-passband mode, no
  PySide6 viewer. These follow the roadmap in the architecture proposal.
