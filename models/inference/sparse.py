"""Incremental inference. No state is shared by distinct networks or views."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _aggregate(
    V, W, G, Dirty, O, D: tl.constexpr, H: tl.constexpr, SPLIT: tl.constexpr
):
    i = tl.program_id(0)
    if tl.load(Dirty + i) == 0:
        return
    j = i % D
    n = i // D
    a = tl.arange(0, H)
    v = V + n * D * H + a
    w = W + (n * 5 * D + j) * D
    # Match either a single reduction or two partial sums, then the dense head order.
    for half in tl.static_range(0, SPLIT):
        if half == 1:
            t0 = s0
            t1 = s1
            t2 = s2
            t3 = s3
            t4 = s4
        s0 = tl.full((H,), 0.0, tl.float32)
        s1 = tl.full((H,), 0.0, tl.float32)
        s2 = tl.full((H,), 0.0, tl.float32)
        s3 = tl.full((H,), 0.0, tl.float32)
        s4 = tl.full((H,), 0.0, tl.float32)
        for block in tl.static_range(0, (D + 31) // 32):
            k = tl.arange(0, 32)
            col = block * 32 + k
            g = tl.load(
                G + i * D + col,
                (col < D)
                & (col >= half * ((D + SPLIT - 1) // SPLIT))
                & (col < (half + 1) * ((D + SPLIT - 1) // SPLIT)),
                0,
            ).to(tl.uint32)
            bits = tl.sum(g << k, 0).to(tl.uint32)
            while bits != 0:
                pos = block * 32 + 31 - libdevice.clz((bits & (0 - bits)).to(tl.int32))
                bits = (bits & (bits - 1)).to(tl.uint32)
                x = tl.load(v + pos * H)
                s0 = tl.fma(x, tl.load(w + pos), s0)
                s1 = tl.fma(x, tl.load(w + pos + D * D), s1)
                s2 = tl.fma(x, tl.load(w + pos + 2 * D * D), s2)
                s3 = tl.fma(x, tl.load(w + pos + 3 * D * D), s3)
                s4 = tl.fma(x, tl.load(w + pos + 4 * D * D), s4)
    if SPLIT == 2:
        s0 += t0
        s1 += t1
        s2 += t2
        s3 += t3
        s4 += t4
    tl.store(O + i * H + a, ((((s0 + s4) + s1) + s2) + s3) * 0.2)


def aggregate(v, w, g, dirty, out, split=1):
    n, d, h = v.shape
    _aggregate[(n * d,)](v, w.contiguous(), g, dirty, out, d, h, split, num_warps=1)
    return out


@triton.jit
def _combine(A, B, C, Y, N: tl.constexpr, RELU: tl.constexpr):
    j = tl.program_id(0) * 512 + tl.arange(0, 512)
    a = tl.load(A + j, j < N, 0.0)
    b = tl.load(B + j, j < N, 0.0)
    c = tl.load(C + j, j < N, 0.0)
    y = ((a + b) + c) * (1.0 / 3.0)
    if RELU:
        y = tl.maximum(y, 0.0)
    tl.store(Y + j, y, j < N)


def combine(cache, relu):
    y = torch.empty_like(cache[0])
    _combine[(triton.cdiv(y.numel(), 512),)](*cache, y, y.numel(), relu)
    return y


from functools import lru_cache


@lru_cache(None)
def compatible(device, n, d, h, tf32):
    """Probe the reduction order of this CUDA shape once. Zero selects the dense decoder."""
    if tf32 or h != 128:
        return False
    rng = torch.Generator(device=device).manual_seed(487)
    v = torch.randn(n, d, h, generator=rng, device=device)
    g = torch.rand(n, d, d, generator=rng, device=device) < 0.35
    g.diagonal(dim1=1, dim2=2).fill_(True)
    w = (
        torch.randn(n, 5, d, d, generator=rng, device=device)
        .masked_fill(~g[:, None], -9e15)
        .softmax(-1)
    )
    ref = (w @ v[:, None]).mean(1)
    for split in (1, 2):
        if torch.equal(ref, aggregate(v, w, g, g.any(-1), torch.empty_like(v), split)):
            return split
    return 0


@triton.jit
def _logits(L, R, G, O, D: tl.constexpr, P: tl.constexpr):
    block = tl.program_id(0)
    n = block // 5
    h = block % 5
    k = tl.program_id(1) * 256 + tl.arange(0, 256)
    valid = k < D * D
    mask = tl.load(G + n * D * D + k, valid, 0)
    x = tl.load(L + (n * D + k // D) * 5 + h, valid, 0.0)
    y = tl.load(R + (n * D + k % D) * 5 + h, valid, 0.0)
    z = x + y
    tl.store(
        O + block * D * D + k, tl.where(mask, tl.where(z > 0.0, z, P * z), -9e15), valid
    )


def weights(l, r, g, slope):
    n, d, _ = l.shape
    out = torch.empty((n, 5, d, d), device=g.device)
    _logits[(n * 5, triton.cdiv(d * d, 256))](l, r, g, out, d, slope, num_warps=4)
    return out.softmax(-1)


@triton.jit
def _update(A, I, O, Idx, F, S, D: tl.constexpr, B: tl.constexpr):
    n = tl.program_id(0)
    ij = tl.load(Idx + n)
    a, b = ij // D, ij % D
    k = tl.arange(0, B)
    r = k[:, None]
    c = k[None, :]
    valid = (r < D) & (c < D)
    off = n * D * D + r * D + c
    graph = tl.load(A + off, valid, 0) | ((r == a) & (c == b))
    inc = tl.load(I + off, valid, 0)
    out = tl.load(O + off, valid, 0)
    src = (tl.max((graph & (r == a)).to(tl.int32), 0) != 0) & (k != a)
    tgt = (tl.max((graph & (c == b)).to(tl.int32), 1) != 0) & (k != b)
    ni = inc | (src[:, None] & src[None, :])
    no = out | (tgt[:, None] & tgt[None, :])
    first = (k == a) | (tl.max(((ni != inc) | (no != out)).to(tl.int32), 1) != 0)
    second = first | (tl.max(((graph | ni | no) & first[None, :]).to(tl.int32), 1) != 0)
    tl.store(A + off, graph, valid)
    tl.store(I + off, ni, valid)
    tl.store(O + off, no, valid)
    tl.store(F + n * D + k, first, k < D)
    tl.store(S + n * D + k, second, k < D)


def update(adj, inc, out, idx, first, second):
    n, d, _ = adj.shape
    _update[(n,)](
        adj, inc, out, idx, first, second, d, triton.next_power_of_2(d), num_warps=4
    )
