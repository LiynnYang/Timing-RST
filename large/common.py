"""Shared partition, block batching, merge and adaptive view scheduling."""

import torch
import numpy as np
from .native import policy, routing_core


def route(net, x, kind, j, cap, strategy, cfg, capacity, predictor):
    n, degree, _ = x.shape
    w = strategy.weight(j)
    tight = cfg["policy"] == "tight"
    th = np.asarray(cfg["thresholds"])
    stats = dict(
        merge_weight=w,
        policy=cfg["policy"],
        cpu_n=0,
        swap_n=0,
        rotate_n=0,
        sparse_rows=0,
        fallback_rows=0,
    )

    # One partition per pass, six candidate parents, two entries and six CPU threads.
    def batch(points, angle=0):
        return policy.Batch(points, 1, 6, 2, 6, capacity, 2, angle)

    def predict(groups, masks=None):
        answers = {}
        for d, all_rows in groups.items():
            rows = all_rows if masks is None else all_rows[masks[d]]
            z = np.empty((len(rows), 2 * (d - 1)), dtype=np.int32)
            for i in range(0, len(rows), cap):
                u = torch.from_numpy(rows[i : i + cap]).cuda()
                z[i : i + cap] = (
                    predictor(net, u.flip(-1) if masks is not None else u, stats=stats)
                    .int()
                    .cpu()
                    .numpy()
                )
            answers[d] = z
        return answers

    def solve(blocks, points, pred, weight, swap=None):
        # Native mask 1 selects identity; 17 adds the axis-swapped view.
        packed = {}
        for d, u in pred.items():
            views = np.zeros((len(u), 8, u.shape[1]), dtype=np.int32)
            views[:, 0] = u
            if swap is not None:
                views[:, 4] = swap[d]
            packed[d] = views.reshape(-1, u.shape[1])
        edges, _ = blocks.finish(packed, weight, 3, 3, 1 if swap is None else 17)
        y, r = routing_core.run(points, edges, 16, 32, 6)
        return strategy.after_merge(points, y, r)

    # Two candidate entry pins per nontrivial block. Keep their rows paired.
    b = batch(x)
    sizes = b.sizes()
    stats.update(
        blocks=sum(map(len, sizes)),
        max_block=max((max(row, default=0) for row in sizes), default=0),
    )
    h = b.inputs()
    pred = predict(h)
    y, r = solve(b, x, pred, w)
    path, aux = b.risk(y)
    tags = b.tags()
    dist = np.maximum(aux[:, 0], 1e-9)
    sums = np.zeros(n)
    counts = np.zeros(n)
    for d, ids in tags.items():
        a = h[d]
        rows = np.arange(len(a))
        u = pred[d]
        lengths = np.abs(a[rows, u[:, 0]] - a[rows, u[:, 1]]).sum(1)
        net_ids = ids[::2, 0] // degree
        np.add.at(sums, net_ids, np.abs(lengths[::2] - lengths[1::2]))
        np.add.at(counts, net_ids, 1)
    f = np.column_stack(
        (
            r[:, 1] / dist,
            aux[:, 1] / dist,
            r[:, 0] / np.maximum(aux[:, 2], 1e-9),
            sums / np.maximum(counts, 1),
        )
    )
    # Radius stretch, path excess, wirelength ratio and entry disagreement.
    trigger = (f > th).any(1)
    B, L = dist * th[0], aux[:, 2] * th[2]

    def remaining():
        return np.flatnonzero(trigger & ((r[:, 1] > B) | (r[:, 0] > L)))

    def accept(ix, edges, scores):
        old = r[ix]
        keep = (scores[:, :2] - old[:, :2]) @ np.array([1 - w, w]) < 0
        keep = strategy.select(old, scores, keep, B[ix], L[ix], tight)
        y[ix[keep]], r[ix[keep]] = edges[keep], scores[keep]

    def reuse(ix):
        return {
            d: pred[d][mask]
            for d, a in tags.items()
            if (mask := np.isin(a[:, 0] // degree, ix)).any()
        }

    # Reuse primary predictions before requesting any additional GPU views.
    ix = np.flatnonzero(trigger)
    if strategy.alternatives is not None and len(ix):
        stats["cpu_n"] = len(ix)
        sub, pr = batch(x[ix]), reuse(ix)
        for alt in strategy.alternatives(w, tight):
            accept(ix, *solve(sub, x[ix], pr, alt))
        ix = remaining()

    if len(ix):
        stats["swap_n"] = len(ix)
        sub, pr = batch(x[ix]), reuse(ix)
        hot = {
            d: (
                (path[ix].ravel()[a] > 0).any(1) | (r[ix, 0] > L[ix])[a[:, 0] // degree]
            )
            for d, a in sub.tags().items()
        }
        add = predict(sub.inputs(), hot)
        swap = {}
        for d, a in pr.items():
            swap[d] = a.reshape(len(a), -1, 2)[:, :, ::-1].reshape(a.shape).copy()
            swap[d][hot[d]] = add[d]
        accept(ix, *solve(sub, x[ix], pr, w, swap))
    ix = remaining()
    # Preserve the calibrated exception for the uniform 0.2 sweep.
    if len(ix) and not (kind == "uniform" and j == 2):
        stats["rotate_n"] = len(ix)
        sub = batch(x[ix], 4)
        accept(ix, *solve(sub, x[ix], predict(sub.inputs()), w))

    y, r = strategy.finalize(x, y, r, kind, j)
    return y, r[:, :2], stats
