import time
import numpy as np
from ..native import enhance


def improve(x, y, j):
    t = time.perf_counter()
    y, b = enhance.bridge(x, y, 6, j, 6)
    t1 = time.perf_counter()
    y, b = enhance.strong(x, y, 12, 48, 6)
    t2 = time.perf_counter()
    y, b = enhance.bridge(x, y, 6, j, 6)
    t3 = time.perf_counter()
    D = np.abs(x.astype("float64") - x[:, 0:1]).sum(2).max(1)
    idx = np.flatnonzero(
        b[:, 1]
        > D * [1.16, 1.12, 1.10, 1.08, 1.065, 1.053, 1.047, 1.04, 1.032, 1.025][j]
    )
    if len(idx):
        u, c = enhance.strong(x[idx], y[idx], 12, 64, 6)
        v, d = enhance.bridge(x[idx], u, 5, min(9, j + 2), 6)
        accept = (d[:, 1] < b[idx, 1]) & (d[:, 0] < b[idx, 0] * 1.014)
        sel = idx[accept]
        y[sel] = v[accept]
        b[sel] = d[accept]
    return (
        y,
        b,
        dict(
            cuts=t1 - t + t3 - t2,
            path=t2 - t1,
            tail=time.perf_counter() - t3,
            ntail=len(idx),
        ),
    )
