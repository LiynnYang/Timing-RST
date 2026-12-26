import time
import numpy as np
from ..native import enhance


def protect(x, y, r, j):
    t = time.perf_counter()
    D = np.abs(x.astype("float64") - x[:, 0:1]).sum(2).max(1)
    ix = np.flatnonzero(
        r[:, 1] > D * [1.18, 1.15, 1.12, 1.11, 1.09, 1.07, 1.06, 1.055, 1.05, 1.045][j]
    )
    selected = 0
    if len(ix):
        u, c = enhance.rescue(x[ix], y[ix], 4, 64, 6)
        v, d = enhance.bridge(x[ix], u, 6, min(9, j + 2), 6)
        ok = (d[:, 1] < r[ix, 1] * 0.99) & (d[:, 0] <= r[ix, 0] * 1.012)
        y[ix[ok]] = v[ok]
        r[ix[ok]] = d[ok, :2]
        selected = int(ok.sum())
    more = np.flatnonzero(
        r[:, 1]
        > D * [1.16, 1.115, 1.10, 1.085, 1.065, 1.055, 1.05, 1.05, 1.045, 1.04][j]
    )
    if len(more):
        u, c = enhance.rescue(x[more], y[more], 4, 64, 6)
        v, d = enhance.bridge(x[more], u, 6, max(6, j), 6)
        ok = (d[:, 1] < r[more, 1] * 0.995) & (d[:, 0] <= r[more, 0] * 1.008)
        y[more[ok]] = v[ok]
        r[more[ok]] = d[ok, :2]
        selected += int(ok.sum())
    return (
        y,
        r,
        dict(protect=time.perf_counter() - t, trigger=len(ix), accepted=selected),
    )
