"""Command line: ``rfsim run diagram.json``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import run
from .budget import cascade, format_cascade
from .units import parse_value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rfsim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate a schemcap-circuit JSON file")
    r.add_argument("diagram")
    r.add_argument("--fs", help="envelope sample rate, e.g. 100k")
    r.add_argument("--tstop", help="record length, e.g. 10m")
    r.add_argument("--no-noise", action="store_true")
    r.add_argument("--seed", type=int)
    r.add_argument("--out", default="results", help="folder for plots")
    r.add_argument("--no-plot", action="store_true")
    r.add_argument("--mode", choices=["envelope", "passband"], help="override the diagram's mode")
    r.add_argument("--wav", action="append", default=[], metavar="NET",
                   help="write NET's baseband (audio) to a WAV file; repeatable")
    r.add_argument("--play", metavar="NET", help="play NET's baseband audio")
    b = sub.add_parser("ber", help="sweep a parameter and plot bit error rate")
    b.add_argument("diagram")
    b.add_argument("--set", required=True, metavar="REF.param=VALUES",
                   help="for example X1.ebn0=0:1:10 (start:step:stop) or X1.ebn0=0,4,8")
    b.add_argument("--demod", help="dig_demod to read (default: the first)")
    b.add_argument("--tstop", help="record length per point, e.g. 20")
    b.add_argument("--seed", type=int)
    b.add_argument("--out", default="results")
    b.add_argument("--no-plot", action="store_true")
    w = sub.add_parser("sweep", help="sweep one or two parameters and tabulate any measurement")
    w.add_argument("diagram")
    w.add_argument("--set", action="append", default=[], metavar="REF.param=VALUES",
                   help="AT1.db=0:10:40 (start:step:stop) or X1.type=Butterworth,Bessel; give it twice "
                        "for a family of curves. Default: the diagram's .sweep line")
    w.add_argument("--measure", action="append", default=[], metavar="WHAT",
                   help="power(NET), power(NET,FREQ), freq(NET), gain, nf, iip3, oip3, snr, ber, evm, mer, "
                        "offset, lock, phase_error, pull or agc_gain; repeat or separate with commas")
    w.add_argument("--fs")
    w.add_argument("--tstop", help="record length per point")
    w.add_argument("--no-noise", action="store_true")
    w.add_argument("--seed", type=int)
    w.add_argument("--mode", choices=["envelope", "passband"])
    w.add_argument("--out", default="results")
    w.add_argument("--no-plot", action="store_true")
    v = sub.add_parser("view", help="open the results viewer window (needs rfsim[viewer])", add_help=False)
    v.add_argument("rest", nargs=argparse.REMAINDER)
    if argv is None:
        import sys

        argv = sys.argv[1:]
    if argv and argv[0] == "view":
        from .viewer import main as view_main

        return view_main(argv[1:])
    args = ap.parse_args(argv)
    if args.cmd == "ber":
        return _ber(args)
    if args.cmd == "sweep":
        return _sweep(args)

    res = run(
        args.diagram,
        fs=parse_value(args.fs) if args.fs else None,
        tstop=parse_value(args.tstop) if args.tstop else None,
        noise=False if args.no_noise else None,
        seed=args.seed,
        mode=args.mode,
    )
    print(res.report(min_dbm=-180))
    stages = cascade(res) if res.settings.mode == "envelope" else []
    if res.settings.mode != "envelope":
        print("\nRF budget: available in envelope mode")
    if stages:
        print("\nRF budget along the main path")
        print(format_cascade(stages))
    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        from .plots import plot_signal_train

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        png = out / (Path(args.diagram).stem + "_signal_train.png")
        plot_signal_train(res, path=str(png))
        print(f"\nsaved {png}")
        if res.measurements:
            from .plots import plot_digital

            png = out / (Path(args.diagram).stem + "_digital.png")
            plot_digital(res, path=str(png))
            print(f"saved {png}")
    if args.wav:
        from .audio import save_wav

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for net in args.wav:
            wav = save_wav(res.signal(net), out / f"{Path(args.diagram).stem}_{net}.wav")
            print(f"saved {wav}")
    if args.play:
        from .audio import play

        play(res.signal(args.play))
    return 0


def _ber(args) -> int:
    from .sweep import ber_curve, format_ber, parse_values, plot_ber

    target, _, vals = args.set.partition("=")
    settings = {"tstop": parse_value(args.tstop) if args.tstop else None, "seed": args.seed}
    scheme, points = ber_curve(args.diagram, target, parse_values(vals), args.demod, **settings)
    print(format_ber(target, points))
    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        png = out / (Path(args.diagram).stem + "_ber.png")
        plot_ber(target, scheme, points, str(png))
        print(f"\nsaved {png}")
    return 0


def _sweep(args) -> int:
    from .sweep import format_sweep, parse_measures, parse_values, plot_sweep, run_sweep, write_csv

    params = {}
    for text in args.set:
        target, _, vals = text.partition("=")
        params[target.strip()] = parse_values(vals)
    settings = {
        "fs": parse_value(args.fs) if args.fs else None,
        "tstop": parse_value(args.tstop) if args.tstop else None,
        "noise": False if args.no_noise else None,
        "seed": args.seed,
        "mode": args.mode,
    }
    measures = [m for text in args.measure for m in parse_measures(text)]
    res = run_sweep(args.diagram, params, measures, **settings)
    print(format_sweep(res))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.diagram).stem + "_sweep"
    print(f"\nsaved {write_csv(res, out / f'{stem}.csv')}")
    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        plot_sweep(res, str(out / f"{stem}.png"))
        print(f"saved {out / f'{stem}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
