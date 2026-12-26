import time
import numpy as np
from ..native import enhance


def extra(x, y, r, k, j):
    t = time.perf_counter()
    if j == 9:
        y, b = enhance.end(x, y, 8, 48, 6)
        r = b[:, :2].copy()
    elif k == "cluster":
        y, b = enhance.extended_bridge(x, y, 5, j, 6)
        r = b[:, :2].copy()
        D = np.abs(x.astype(float) - x[:, 0:1]).sum(2).max(1)
        ix = np.flatnonzero(
            r[:, 1] > D * [1.17, 1.13, 1.105, 1.09, 1.075, 1.06, 1.055, 1.05, 1.05][j]
        )
        if len(ix):
            u, c = enhance.deep(x[ix], y[ix], 6, 64, 6)
            v, d = enhance.extended_bridge(x[ix], u, 4, 9, 6)
            ok = (d[:, 1] < r[ix, 1] * 0.995) & (d[:, 0] <= r[ix, 0] * 1.019)
            y[ix[ok]] = v[ok]
            r[ix[ok]] = d[ok, :2]
        if j >= 7:
            ix = np.flatnonzero(r[:, 1] > 1.055 * D)
            if len(ix):
                u, c = enhance.tie(x[ix], y[ix], 4, 64, 6)
                v, d = enhance.extended_bridge(x[ix], u, 5, 9, 6)
                ok = (d[:, 1] < r[ix, 1] * 0.975) & (d[:, 0] <= r[ix, 0] * 1.042)
                y[ix[ok]] = v[ok]
                r[ix[ok]] = d[ok, :2]
    return y, r, time.perf_counter() - t
