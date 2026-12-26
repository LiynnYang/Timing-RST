"""One independent autoregressive trajectory per row, in the input view.

All three aggregates in a layer are cached until any adjacency row changes.
Layer two also invalidates neighbors that depend on a changed first-layer row.
"""

import torch
from .decoder import project, pair, attend, linear, greedy as baseline
from .sparse import update, weights, aggregate, combine, compatible


def compact(layer, h):
    for conv in (layer.conv1, layer.conv2, layer.conv3):
        value = conv.W(h)
        wl, wr = conv.a.weight.chunk(2, dim=1)
        yield value, linear(value, wl, conv.a.bias), linear(
            value, wr
        ), conv.leakyRelu.negative_slope


def incremental(features, graphs, dirty, cache, split, relu=False):
    for i, ((value, l, r, p), graph) in enumerate(zip(features, graphs)):
        w = weights(l, r, graph, p)
        aggregate(value, w, graph, dirty, cache[i], split)
    return combine(cache, relu)


def greedy(net, x, audit=False, stats=None):
    if net.training:
        raise ValueError("evaluation mode required")
    batch, d, _ = x.shape

    split = compatible(
        x.device, batch, d, net.d_model, torch.backends.cuda.matmul.allow_tf32
    )
    if not split or net.gat.conv1.conv1.a.out_features != 5:
        if stats is not None:
            stats["fallback_rows"] += batch
        return baseline(net, x)
    if stats is not None:
        stats["sparse_rows"] += batch
    dev = x.device
    row = torch.arange(batch, device=dev)
    adj = torch.eye(d, dtype=torch.bool, device=dev).repeat(batch, 1, 1)
    incoming, outgoing = adj.clone(), adj.clone()
    seen = torch.zeros((batch, d), device=dev, dtype=torch.long)
    seen[:, 0] = 1
    h = net.encoder(net.embedder(torch.cat((x, seen.unsqueeze(-1).float()), -1)), None)
    fc, bn = net.fc
    left, right = fc.weight.chunk(2, dim=1)
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    shift = (fc.bias - bn.running_mean) * scale + bn.bias
    wl = left * scale[:, None]
    wr = right * scale[:, None]
    fixed = list(compact(net.gat.conv1, h))
    caches = [[torch.empty_like(h) for _ in range(3)] for _ in range(2)]
    first = torch.ones((batch, d), dtype=torch.bool, device=dev)
    second = first.clone()
    result = []
    for step in range(d - 1):
        graphs = (adj, incoming, outgoing)
        hidden = incremental(fixed, graphs, first, caches[0], split, True)
        nodes = incremental(
            compact(net.gat.conv2, hidden), graphs, second, caches[1], split
        )
        if audit:
            assert torch.equal(
                hidden, attend(project(net.gat.conv1, h), graphs).relu()
            ), ("gat1", step)
            assert torch.equal(nodes, attend(project(net.gat.conv2, hidden), graphs)), (
                "gat2",
                step,
            )
        idx = seen.argsort(dim=1, descending=True, stable=True)
        z = nodes.gather(1, idx[:, :, None].expand_as(nodes))
        ge = net.graph_emb
        query = ge.relu(
            ge.w1(ge.glimpse_unvisited(z[:, step + 1 :]))
            + ge.w2(ge.glimpse_visited(z[:, : step + 1]))
        )
        l = linear(nodes, wl, shift) + net.ptr.w_l(query)[:, None]
        r = linear(nodes, wr)
        idx = pair(l, r, net.ptr.v, seen)
        a, b = idx // d, idx % d
        result.extend([a, b])
        seen.scatter_(1, a[:, None], 1)
        seen.scatter_(1, b[:, None], 1)
        if d <= 64:
            update(adj, incoming, outgoing, idx, first, second)
            continue
        adj.view(batch, -1).scatter_(1, idx[:, None], 1)
        source = adj[row, a]
        target = adj.transpose(1, 2)[row, b]
        source.scatter_(1, a[:, None], 0)
        target.scatter_(1, b[:, None], 0)
        ni = incoming | (source[:, None, :] & source[:, :, None])
        no = outgoing | (target[:, None, :] & target[:, :, None])
        first = ((ni ^ incoming) | (no ^ outgoing)).any(-1)
        first.scatter_(1, a[:, None], True)
        incoming, outgoing = ni, no
        second = first | ((adj | ni | no) & first[:, None, :]).any(-1)
    return torch.stack(result, 1)
