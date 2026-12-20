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
    args = ap.parse_args(argv)

    res = run(
        args.diagram,
        fs=parse_value(args.fs) if args.fs else None,
        tstop=parse_value(args.tstop) if args.tstop else None,
        noise=False if args.no_noise else None,
        seed=args.seed,
    )
    print(res.report(min_dbm=-180))
    stages = cascade(res)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
