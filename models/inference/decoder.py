"""Dense fallback and shared fused pointer scorer."""

import torch
import triton
import triton.language as tl
from torch.nn.functional import linear
from triton.language.extra.cuda import libdevice


@triton.jit
def _pair(L, R, V, S, O, D: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    ids = tl.program_id(1) * B + tl.arange(0, B)
    a = ids // D
    b = ids % D
    valid = (ids < D * D) & (tl.load(S + i * D + a, a < D, 0) != tl.load(S + i * D + b))
    c = tl.arange(0, H)
    x = tl.load(L + (i * D + a[:, None]) * H + c[None, :], valid[:, None], 0.0).to(
        tl.float32
    )
    y = tl.load(R + (i * D + b[:, None]) * H + c[None, :], valid[:, None], 0.0).to(
        tl.float32
    )
    z = tl.load(V + c).to(tl.float32)
    val = tl.sum(libdevice.tanh(x + y) * z[None, :], 1)
    tl.store(
        O + i * D * D + ids,
        tl.where(valid, libdevice.tanh(val), -float("inf")),
        ids < D * D,
    )


def pair(l, r, v, seen):
    n, d, h = l.shape
    o = torch.empty((n, d * d), device=l.device)
    _pair[(n, triton.cdiv(d * d, 32))](
        l.contiguous(), r.contiguous(), v.contiguous(), seen, o, d, h, 32
    )
    return o.argmax(1)


def project(layer, h):
    for conv in (layer.conv1, layer.conv2, layer.conv3):
        value = conv.W(h)
        wl, wr = conv.a.weight.chunk(2, dim=1)
        left = linear(value, wl, conv.a.bias)
        right = linear(value, wr)
        energy = conv.leakyRelu(left[:, :, None] + right[:, None, :]).permute(
            0, 3, 1, 2
        )
        yield value, energy


def attend(features, graphs):
    parts = []
    for (value, energy), graph in zip(features, graphs):
        logits = energy.masked_fill(graph[:, None] == 0, -9e15)
        weights = logits.softmax(-1)
        parts.append((weights @ value[:, None]).mean(1))
    return torch.stack(parts, 2).mean(2)


def greedy(net, x):
    if net.training:
        raise ValueError("evaluation mode required")
    batch, d, _ = x.shape
    dev = x.device
    row = torch.arange(batch, device=dev)
    adj = torch.eye(d, dtype=torch.long, device=dev).repeat(batch, 1, 1)
    incoming = outgoing = adj.clone()
    seen = torch.zeros((batch, d), device=dev, dtype=torch.long)
    seen[:, 0] = 1
    h = net.encoder(net.embedder(torch.cat((x, seen.unsqueeze(-1).float()), -1)), None)
    fc, bn = net.fc
    left, right = fc.weight.chunk(2, dim=1)
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    shift = (fc.bias - bn.running_mean) * scale + bn.bias
    wl = left * scale[:, None]
    wr = right * scale[:, None]
    fixed = list(project(net.gat.conv1, h))
    result = []
    for step in range(d - 1):
        graphs = (adj, incoming, outgoing)
        hidden = attend(fixed, graphs).relu()
        nodes = attend(project(net.gat.conv2, hidden), graphs)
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
        adj.view(batch, -1).scatter_(1, idx[:, None], 1)
        source = adj[row, a]
        target = adj.transpose(1, 2)[row, b]
        source.scatter_(1, a[:, None], 0)
        target.scatter_(1, b[:, None], 0)
        incoming = incoming | (source[:, None, :] * source[:, :, None])
        outgoing = outgoing | (target[:, None, :] * target[:, :, None])
    return torch.stack(result, 1)
