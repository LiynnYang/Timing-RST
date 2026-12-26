"""Pack views in view-major order, restore bend orientation and select per net."""

import time
import torch
import numpy as np
from large.native import routing_core
from .incremental import greedy


def decode(net, x, weight, views, cap, pack=2, predictor=greedy, stats=None):
    if views not in (1, 8) or min(cap, pack) < 1:
        raise ValueError("Expected one or eight views and positive batch limits")
    torch.cuda.synchronize()
    start = time.perf_counter()
    n, d, _ = x.shape
    u = torch.from_numpy(x).cuda()
    batches = []
    events = []

    def view(t):
        if not t:
            return u
        a, b = (u.flip(-1) if t >= 4 else u).unbind(-1)
        return torch.stack((1 - a if t & 1 else a, 1 - b if t & 2 else b), -1)

    # Keep view-major ordering even if a microbatch crosses view boundaries.
    for first in range(0, views, pack):
        last = min(views, first + pack)
        z = (
            view(first)
            if last - first == 1
            else torch.cat([view(t) for t in range(first, last)])
        )
        for chunk in z.split(cap):
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            if d <= 2:
                pred = torch.arange(2 * (d - 1), device=u.device).expand(len(chunk), -1)
            else:
                pred = predictor(net, chunk, stats=stats)
            end.record()
            events.append((begin, end))
            batches.append(pred.int())
    all_edges = torch.cat(batches)
    if views == 8:
        # Transposing x and y swaps the endpoints encoding each L-shaped bend.
        swapped = all_edges[4 * n :].view(4 * n, d - 1, 2)
        swapped.copy_(swapped.flip(-1))
    candidates = all_edges.cpu().numpy()
    if d == 1:
        metrics = np.zeros((views * n, 2))
    else:
        # Zero repair rounds: only compute L and R on the original coordinates.
        _, metrics = routing_core.run(np.tile(x, (views, 1, 1)), candidates, 0, 1, 6)
    score = metrics[:, :2] @ np.array([1 - weight, weight])
    ids = np.argmin(score.reshape(views, n), axis=0) * n + np.arange(n)
    edges, lr = candidates[ids], metrics[ids, :2]
    torch.cuda.synchronize()
    total = (time.perf_counter() - start) * 1000 / n
    gpu = sum(a.elapsed_time(b) for a, b in events) / n
    return edges, lr, gpu, total
