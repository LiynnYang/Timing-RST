"""Options and result format common to direct and block inference."""

import argparse
from pathlib import Path
import numpy as np
from .data import inputs, write_csv


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser(description, large=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--degree",
        type=positive,
        help="infer from input or default to " + ("1000" if large else "30"),
    )
    p.add_argument(
        "--count",
        "--eval_size",
        type=positive,
        default=8 if large else 500,
        help="generated nets only",
    )
    p.add_argument("--seed", type=int, default=720000 if large else 830000)
    p.add_argument("--input", type=Path, help="NumPy [nets, degree, 2], source first")
    p.add_argument("--kind", choices=["uniform", "cluster", "both"], default="uniform")
    p.add_argument("--batch", "--batch_size", type=positive, default=1000)
    p.add_argument(
        "--weight", type=float, default=0.5, choices=[j / 10 for j in range(10)]
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path)
    return p


def datasets(args, default):
    if args.input and args.kind == "both":
        raise ValueError("Select one distribution for an input file")
    for kind in (["uniform", "cluster"] if args.kind == "both" else [args.kind]):
        d = args.degree if args.input else args.degree or default
        yield kind, inputs(d, args.count, args.seed, kind, args.input)


def save(args, rows, kind, x, edges, scores, ms, stats):
    from .runtime import verify

    err = verify(x, edges, scores)
    mode = getattr(args, "mode", "small")
    out = args.out or Path("results") / mode
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{kind}.npz", points=x, edges=edges, scores=scores, weight=args.weight
    )
    row = dict(
        mode=mode,
        kind=kind,
        weight=args.weight,
        n=len(x),
        degree=x.shape[1],
        batch=args.batch,
        ms=ms,
        L=float(scores[:, 0].mean()),
        R=float(scores[:, 1].mean()),
        check=err,
        **stats,
    )
    rows.append(row)
    write_csv(out / "summary.csv", rows)
    print(row, flush=True)
