"""Shared input and benchmark files. Coordinates use the same grid as SALT."""

import csv
import numpy as np


def inputs(degree, count, seed, kind, path=None):
    if path:
        x = np.load(path, allow_pickle=False)
        if x.ndim == 2:
            x = x[None]
        if (
            x.ndim != 3
            or x.shape[2] != 2
            or not len(x)
            or x.shape[1] < 1
            or (degree is not None and degree != x.shape[1])
        ):
            raise ValueError(f"Expected [N,{degree},2] or [{degree},2]")
    else:
        if count <= 0:
            raise ValueError("count must be positive")
        nets = []
        while len(nets) < count:
            rng = np.random.default_rng(seed)
            seed += 1
            if kind == "uniform":
                z = rng.random((degree, 2))
            else:
                centers = rng.uniform(0.15, 0.85, (8, 2))
                z = centers[rng.integers(8, size=degree)] + rng.normal(
                    0, 0.035, (degree, 2)
                )
            z = z.round(6)
            if len(np.unique(z, axis=0)) == degree:
                nets.append(z)
        x = np.asarray(nets)
    x = np.ascontiguousarray(x, dtype=np.float32)
    degree = x.shape[1]
    if not np.isfinite(x).all() or any(len(np.unique(z, axis=0)) != degree for z in x):
        raise ValueError("Each net must have finite, distinct points")
    return x


def write_csv(path, rows):
    with path.open("w", newline="") as h:
        w = csv.DictWriter(
            h, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)
