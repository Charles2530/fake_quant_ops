"""EF-UOS QDQ for WGRAD: G.T receives feedback; X.T supplies beta.

GEMM still uses the caller's BF16/FP32 compute dtype, not native FP4.
Beta uses all valid within-block adjacent X pairs and sum(X[t>=1]**2).
"""
import torch
import torch.nn.functional as F


def _round_even(x):
    a = x.abs()
    q = torch.zeros_like(a)
    for threshold, level, inclusive in ((.25, .5, False), (.75, 1., True),
            (1.25, 1.5, False), (1.75, 2., True), (2.5, 3., False),
            (3.5, 4., True), (5., 6., False)):
        q = torch.where(a >= threshold if inclusive else a > threshold, level, q)
    return q.copysign(x)


def _reference_quant(x, beta):
    shape = x.shape
    blocks = F.pad(x.float(), (0, -shape[-1] % 32)).reshape(-1, 32)
    maximum = blocks.abs().amax(-1, keepdim=True)
    scale = torch.exp2((maximum.clamp_min(torch.finfo(torch.float32).tiny).log2().floor() - 2).clamp(-127, 127))
    scale = torch.where(maximum == 0, 1., torch.where(maximum / scale > 7.25, scale * 2, scale))
    carry = torch.zeros_like(scale[:, 0])
    result = torch.empty_like(blocks)
    for t in range(32):
        u = blocks[:, t] / scale[:, 0] + beta * carry
        q = _round_even(u)
        carry = (u - q).clamp(-1, 1)
        result[:, t] = q * scale[:, 0]
    return result.reshape(*shape[:-1], -(-shape[-1] // 32) * 32)[..., :shape[-1]]


def quantize_wgrad(g, x, *, valid_k=None, feedback=True):
    """Return QDQ operands for G.T @ X; beta stays on device."""
    if g.ndim != 2 or x.ndim != 2 or g.shape[1] != x.shape[1]:
        raise ValueError("EF-UOS expects two matrices with the same contraction axis")
    g, x = g.detach().float().contiguous(), x.detach().float().contiguous()
    k = x.shape[1] if valid_k is None else valid_k
    if not 0 < k <= x.shape[1]:
        raise ValueError("valid_k must cover the unpadded contraction axis")
    if not x.is_cuda:
        b = F.pad(x[:, :k], (0, -k % 32)).reshape(-1, 32)
        den = b[:, 1:].square().sum()
        beta = (b[:, :-1] * b[:, 1:]).sum() / den.clamp_min(torch.finfo(torch.float32).tiny)
        return _reference_quant(g, beta if feedback else 0.), _reference_quant(x, 0.)
    return _cuda_quantize(g, x, k, feedback)


# Imported lazily by paired_gemm; ordinary QAT has no Triton dependency.
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _rn(v):
    a = tl.abs(v)
    q = tl.where(a > .25, .5, 0.)
    q = tl.where(a >= .75, 1., q)
    q = tl.where(a > 1.25, 1.5, q)
    q = tl.where(a >= 1.75, 2., q)
    q = tl.where(a > 2.5, 3., q)
    q = tl.where(a >= 3.5, 4., q)
    q = tl.where(a > 5., 6., q)
    return libdevice.copysign(q, v)


@triton.jit
def _stats(X, S, N: tl.constexpr, K: tl.constexpr, VALID_K: tl.constexpr, P: tl.constexpr):
    i = tl.program_id(0) * P + tl.arange(0, P)
    col = i % K
    valid = (i < N) & (col < VALID_K) & (col % 32 != 0)
    curr = tl.load(X + i, valid, 0).to(tl.float32)
    prev = tl.load(X + i - 1, valid, 0).to(tl.float32)
    tl.store(S + 2 * tl.program_id(0), tl.sum(curr * prev, 0))
    tl.store(S + 2 * tl.program_id(0) + 1, tl.sum(curr * curr, 0))


@triton.jit
def _qdq(X, Y, BETA, K: tl.constexpr, NB: tl.constexpr, TOTAL: tl.constexpr,
         FEEDBACK: tl.constexpr, P: tl.constexpr):
    block = tl.program_id(0) * P + tl.arange(0, P)
    row, start = block // NB, block % NB * 32
    t = tl.arange(0, 32)
    col = start[:, None] + t[None, :]
    valid = (block[:, None] < TOTAL) & (col < K)
    values = tl.load(X + row[:, None] * K + col, valid, 0).to(tl.float32)
    m = tl.max(tl.abs(values), 1)
    exponent = tl.maximum(-127., tl.minimum(127., tl.floor(tl.log2(tl.where(m > 0, m, 1.))) - 2.))
    s0 = tl.exp2(exponent)
    scale = tl.where(m == 0, 1., tl.where(m / s0 > 7.25, 2. * s0, s0))
    if FEEDBACK:
        beta = tl.load(BETA)
        carry = tl.full((P,), 0., tl.float32)
        for j in range(32):
            c = start + j
            v = tl.load(X + row * K + c, (block < TOTAL) & (c < K), 0).to(tl.float32)
            u = v / scale + beta * carry
            q = _rn(u)
            carry = tl.minimum(1., tl.maximum(-1., u - q))
            tl.store(Y + row * K + c, q * scale, (block < TOTAL) & (c < K))
    else:
        tl.store(Y + row[:, None] * K + col, _rn(values / scale[:, None]) * scale[:, None], valid)


def _cuda_quantize(g, x, valid_k, feedback):
    beta = torch.zeros((), device=x.device)
    if feedback:
        partial = torch.empty((triton.cdiv(x.numel(), 4096), 2), device=x.device)
        _stats[(len(partial),)](x, partial, x.numel(), x.shape[1], valid_k, 4096)
        sums = partial.sum(0)
        beta = torch.where(sums[1] > 0, sums[0] / sums[1], 0.)
    result = []
    for value, use_feedback in ((g, feedback), (x, False)):
        output = torch.empty_like(value)
        nb = triton.cdiv(value.shape[1], 32)
        total = value.shape[0] * nb
        _qdq[(triton.cdiv(total, 64),)](value, output, beta, value.shape[1], nb, total, use_feedback, 64,
                                     num_warps=4, enable_fp_fusion=False)
        result.append(output)
    return tuple(result)
