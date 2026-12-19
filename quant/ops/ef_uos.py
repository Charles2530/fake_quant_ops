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


def _scale_for_block(block, scale_rule):
    maximum = block.abs().max()
    if maximum == 0:
        return torch.tensor(1., dtype=block.dtype, device=block.device)
    exponent = torch.floor(torch.log2(maximum.clamp_min(torch.finfo(block.dtype).tiny))) - 2
    exponent = exponent.clamp(-127, 127)
    scale = torch.exp2(exponent)
    if scale_rule == "floor_plus1":
        scale = scale * 2
    elif scale_rule == "uos" and maximum / scale > 7.25:
        scale = scale * 2
    return scale


def _reference_block(block, beta, scale_rule="uos", feedback=True):
    """Scalar oracle for one complete B32 feedback trajectory or EF-DAS."""
    block = block.float()
    base = _scale_for_block(block, "floor")
    candidates = (base, base * 2) if scale_rule == "das" and feedback else (
        _scale_for_block(block, scale_rule),
    )
    best = None
    for scale in candidates:
        carry = torch.tensor(0., dtype=torch.float32, device=block.device)
        result = torch.empty_like(block)
        sse = torch.tensor(0., dtype=torch.float64, device=block.device)
        for t in range(32):
            u = block[t] / scale + beta * carry if feedback else block[t] / scale
            q = _round_even(u)
            carry = (u - q).clamp(-1, 1) if feedback else carry
            result[t] = q * scale
            sse = sse + (block[t].double() - result[t].double()).square()
        if best is None or sse < best[0]:
            best = (sse, result, scale, carry)
    return best[1], best[2], best[0]


def _reference_quant(x, beta, scale_rule="uos", feedback=True):
    shape = x.shape
    blocks = F.pad(x.float(), (0, -shape[-1] % 32)).reshape(-1, 32)
    result = torch.empty_like(blocks)
    for row in range(blocks.shape[0]):
        result[row], _, _ = _reference_block(blocks[row], beta, scale_rule, feedback)
    return result.reshape(*shape[:-1], -(-shape[-1] // 32) * 32)[..., :shape[-1]]


def quantize_wgrad(g, x, *, valid_k=None, feedback=True, scale_rule="uos", rounding=None):
    """Return QDQ operands for G.T @ X with independent scale and feedback rules."""
    if g.ndim != 2 or x.ndim != 2 or g.shape[1] != x.shape[1]:
        raise ValueError("EF-UOS expects two matrices with the same contraction axis")
    g, x = g.detach().float().contiguous(), x.detach().float().contiguous()
    k = x.shape[1] if valid_k is None else valid_k
    if not 0 < k <= x.shape[1]:
        raise ValueError("valid_k must cover the unpadded contraction axis")
    if rounding is not None:
        if rounding not in {"nearest", "ef", "ef_uos", "uos_rne"}:
            raise ValueError(f"unsupported WGRAD rounding={rounding!r}")
        feedback = rounding in {"ef", "ef_uos"}
    if scale_rule not in {"floor", "uos", "das"}:
        raise ValueError(f"unsupported WGRAD scale_rule={scale_rule!r}")
    if scale_rule == "das" and not feedback:
        from ..qat import quantize_mxfp4
        return quantize_mxfp4(g, 32, "das"), quantize_mxfp4(x, 32, "das")
    if not x.is_cuda:
        b = F.pad(x[:, :k], (0, -k % 32)).reshape(-1, 32)
        den = b[:, 1:].square().sum()
        beta = (b[:, :-1] * b[:, 1:]).sum() / den.clamp_min(torch.finfo(torch.float32).tiny)
        b = beta if feedback else torch.tensor(0.)
        qg = _reference_quant(g, b, scale_rule, feedback)
        if scale_rule == "das":
            from ..qat import quantize_mxfp4
            qx = quantize_mxfp4(x, 32, "das")
        else:
            qx = _reference_quant(x, torch.tensor(0.), scale_rule, False)
        return qg, qx
    return _cuda_quantize(g, x, k, feedback, scale_rule)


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
         FEEDBACK: tl.constexpr, SCALE_RULE: tl.constexpr, P: tl.constexpr):
    block = tl.program_id(0) * P + tl.arange(0, P)
    row, start = block // NB, block % NB * 32
    t = tl.arange(0, 32)
    col = start[:, None] + t[None, :]
    valid = (block[:, None] < TOTAL) & (col < K)
    values = tl.load(X + row[:, None] * K + col, valid, 0).to(tl.float32)
    m = tl.max(tl.abs(values), 1)
    exponent = tl.maximum(-127., tl.minimum(127., tl.floor(tl.log2(tl.where(m > 0, m, 1.))) - 2.))
    s0 = tl.exp2(exponent)
    uos_scale = tl.where(m == 0, 1., tl.where(m / s0 > 7.25, 2. * s0, s0))
    scale = tl.where(SCALE_RULE == 1, uos_scale, s0)
    if FEEDBACK:
        beta = tl.load(BETA)
        if SCALE_RULE == 2:
            carry0 = tl.full((P,), 0., tl.float32)
            carry1 = tl.full((P,), 0., tl.float32)
            loss0 = tl.zeros((P,), tl.float32)
            loss1 = tl.zeros((P,), tl.float32)
            for j in range(32):
                c = start + j
                valid_j = (block < TOTAL) & (c < K)
                v = tl.load(X + row * K + c, valid_j, 0).to(tl.float32)
                u0 = v / s0 + beta * carry0
                u1 = v / (2. * s0) + beta * carry1
                q0 = _rn(u0)
                q1 = _rn(u1)
                carry0 = tl.minimum(1., tl.maximum(-1., u0 - q0))
                carry1 = tl.minimum(1., tl.maximum(-1., u1 - q1))
                loss0 += (v - q0 * s0) * (v - q0 * s0)
                loss1 += (v - q1 * (2. * s0)) * (v - q1 * (2. * s0))
            choose1 = loss1 < loss0
            carry = tl.zeros((P,), tl.float32)
            selected = tl.where(choose1, 2. * s0, s0)
            for j in range(32):
                c = start + j
                valid_j = (block < TOTAL) & (c < K)
                v = tl.load(X + row * K + c, valid_j, 0).to(tl.float32)
                u = v / selected + beta * carry
                q = _rn(u)
                carry = tl.minimum(1., tl.maximum(-1., u - q))
                tl.store(Y + row * K + c, q * selected, valid_j)
        else:
            carry = tl.full((P,), 0., tl.float32)
            for j in range(32):
                c = start + j
                valid_j = (block < TOTAL) & (c < K)
                v = tl.load(X + row * K + c, valid_j, 0).to(tl.float32)
                u = v / scale + beta * carry
                q = _rn(u)
                carry = tl.minimum(1., tl.maximum(-1., u - q))
                tl.store(Y + row * K + c, q * scale, valid_j)
    else:
        tl.store(Y + row[:, None] * K + col, _rn(values / scale[:, None]) * scale[:, None], valid)


def _cuda_quantize(g, x, valid_k, feedback, scale_rule="uos"):
    beta = torch.zeros((), device=x.device)
    if feedback:
        partial = torch.empty((triton.cdiv(x.numel(), 4096), 2), device=x.device)
        _stats[(len(partial),)](x, partial, x.numel(), x.shape[1], valid_k, 4096)
        sums = partial.sum(0)
        beta = torch.where(sums[1] > 0, sums[0] / sums[1], 0.)
    result = []
    for value, use_feedback in ((g, feedback), (x, False)):
        if value is x and scale_rule == "das":
            from ..qat import quantize_mxfp4
            result.append(quantize_mxfp4(value, 32, "das"))
            continue
        output = torch.empty_like(value)
        nb = triton.cdiv(value.shape[1], 32)
        total = value.shape[0] * nb
        rule = {"floor": 0, "uos": 1, "das": 2}[scale_rule]
        _qdq[(triton.cdiv(total, 64),)](value, output, beta, value.shape[1], nb, total, use_feedback, rule, 64,
                                     num_warps=4, enable_fp_fusion=False)
        result.append(output)
    return tuple(result)
