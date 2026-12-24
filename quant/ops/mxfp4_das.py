"""PyTorch and CUDA MXFP4 B32 fake quantization with nearest rounding."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F


_DTYPES = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_MODES = {"floor": 0, "das": 1, "naive": 2, "das-opt": 3}


@lru_cache(maxsize=1)
def _library():
    from torch.utils.cpp_extension import CUDA_HOME, get_default_build_root

    if CUDA_HOME is None:
        raise RuntimeError("DAS CUDA requires a CUDA toolkit")
    source = Path(__file__).with_name("mxfp4_das.cu")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    capability = torch.cuda.get_device_capability()
    root = Path(get_default_build_root()) / f"fake_quant_ops_mxfp4_das_{source_hash}_sm{capability[0]}{capability[1]}"
    root.mkdir(parents=True, exist_ok=True)
    library = root / "qdq.so"
    if not library.exists():
        temporary = root / f"qdq.{os.getpid()}.tmp.so"
        command = [
            str(Path(CUDA_HOME) / "bin/nvcc"), "-std=c++17", "-O3", "--ftz=false", "--fmad=false",
            f"-arch=sm_{capability[0]}{capability[1]}", "-shared", "-Xcompiler", "-fPIC",
            str(source), "-o", str(temporary),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            os.replace(temporary, library)
        except subprocess.CalledProcessError as error:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"DAS CUDA compilation failed:\n{error.stderr}") from error
    function = ctypes.CDLL(str(library)).mxfp4_fp_qdq
    pointer = ctypes.c_void_p
    function.argtypes = [pointer, pointer, ctypes.c_int64, ctypes.c_int, ctypes.c_int, pointer, pointer]
    function.restype = ctypes.c_int
    return function


def _padded_rows(x, scale_rule, axis):
    if x.dtype not in _DTYPES:
        raise TypeError("MXFP4 QDQ expects an FP32, BF16, or FP16 tensor")
    if scale_rule not in _MODES:
        raise ValueError("MXFP4 QDQ supports floor, das, das-opt, and naive")
    if not -x.ndim <= axis < x.ndim:
        raise ValueError(f"Invalid quantization axis {axis} for a {x.ndim}-D tensor")
    moved = x.detach().movedim(axis, -1)
    padding = -moved.shape[-1] % 32
    if padding:
        moved = F.pad(moved, (0, padding))
    return moved.contiguous()


def _qdq_nearest(z, scale):
    # Match the project's nearest rounding: exact ties go away from zero.
    a = z.abs()
    step = torch.where(a < 2, .5, torch.where(a < 4, 1., 2.))
    code = (a / step + .5).floor().mul(step).clamp_max(6) * z.sign()
    return code * scale


def _das_score_sum(normalized):
    """Compute (SSE(2s) - SSE(s)) / s**2 without materializing both candidates."""
    z = normalized.abs()
    # Keep the two triangles separate so the distances are exact in FP32.
    cost = (0.25 - (z - 0.5).abs()).clamp_min(0) + (0.25 - (z - 1.5).abs()).clamp_min(0)
    gain = 4.0 * (z - 7.0).clamp_min(0)
    # FP32 addition of 0.5 rounds up at the predecessors of 0.25 and 0.5.
    # Mirror score() in the CUDA kernel at those two representable inputs.
    cost = torch.where(z == 0.25 - 2.0**-26, z - 0.25, cost)
    cost = torch.where(z == 0.5 - 2.0**-25, 0.75 - z, cost)
    return (cost - gain).sum(dim=-1, keepdim=True, dtype=torch.float64)


def _das_score_sum_16(normalized):
    # Both triangles fold exactly for FP16/BF16 inputs. The 32 terms
    # have at most 12 fractional bits and sum exactly in FP32.
    z = normalized.abs()
    cost = (0.25 - ((z - 1).abs() - 0.5).abs()).clamp_min(0)
    return (cost - 4 * (z - 7).clamp_min(0)).sum(-1, keepdim=True)


@lru_cache(maxsize=2)
def _compiled_score(score=_das_score_sum):
    return torch.compile(score, dynamic=True, fullgraph=True)


def quantize_mxfp4_python(x, *, scale_rule="floor", axis=-1, return_scale=False, compile_score=False):
    """Run B32 QDQ on CPU or GPU using PyTorch operations.

    'floor' uses the OCP scale s. 'das' evaluates a block score and encodes
    once. 'naive' compares both reconstructed candidates using FP64 MSE.
    'das-opt' also considers s/2. Ties retain s. Set compile_score=True
    to fuse the DAS reduction.
    Scales have the quantization axis last, with one FP32 value per block.
    """
    moved = _padded_rows(x, scale_rule, axis)
    blocks = moved.reshape(-1, 32).float()
    peak = blocks.abs().amax(-1, keepdim=True)
    if scale_rule == "das-opt":
        # Avoid rounding log2 up just below powers of two.
        exponent = (peak.view(torch.int32) >> 23) - 129
    else:
        exponent = peak.clamp_min(torch.finfo(torch.float32).tiny).log2().floor() - 2
    # Match _quantize_mx at the subnormal scale 2**-127 on CUDA.
    scale = 2.0 ** exponent.clamp_min(-127).float()
    scale = torch.where(torch.isfinite(peak), scale, float("nan"))
    normalized = blocks / scale

    if scale_rule == "naive":
        fine = _qdq_nearest(normalized, scale).to(x.dtype)
        coarse = _qdq_nearest(normalized * 0.5, scale * 2).to(x.dtype)
        source = blocks.double()
        fine_mse = (source - fine).square().mean(-1, keepdim=True)
        coarse_mse = (source - coarse).square().mean(-1, keepdim=True)
        choose_coarse = coarse_mse < fine_mse
        output = torch.where(choose_coarse, coarse, fine)
        if return_scale:
            scale = torch.where(choose_coarse, scale * 2, scale)
    else:
        if scale_rule == "das-opt":
            if x.dtype == torch.float32:
                # The predecessor of 0.25 can favor 2s even below 7s.
                # Compare both gains in units of s**2, including ties.
                score = _compiled_score() if compile_score else _das_score_sum
                upper, lower = score(torch.stack((normalized, 2 * normalized))).unbind()
                fits = (exponent < 125) | (peak < 7 * scale)
                half = (exponent > -127) & (lower > 0) & (lower >= -4 * upper)
                factor = torch.where(half, .5, torch.where(fits & (upper < 0), 2., 1.))
            else:
                # At most one adjacent pair can improve upon the base.
                low = (exponent > -127) & (peak < 4.46875 * scale)
                limit = 13 if x.dtype == torch.float16 else 125
                score = _compiled_score(_das_score_sum_16) if compile_score else _das_score_sum_16
                diff = score(normalized * torch.where(low, 2., 1.))
                double = ~low & (exponent < limit) & (diff < 0)
                factor = torch.where(low & (diff > 0), .5, torch.where(double, 2., 1.))
            scale = scale * factor
            normalized = blocks / scale
        elif scale_rule == "das":
            score = _compiled_score() if compile_score else _das_score_sum
            # At the top exponent, a peak >= 7s would round to 8s and overflow.
            limit = 13 if x.dtype == torch.float16 else 125
            fits = (exponent < limit) | ((exponent == limit) & (peak < 7 * scale))
            choose_coarse = (score(normalized) < 0) & fits
            scale = torch.where(choose_coarse, scale * 2, scale)
            normalized = torch.where(choose_coarse, normalized * 0.5, normalized)
        output = _qdq_nearest(normalized, scale).to(x.dtype)

    result = output.reshape_as(moved)[..., :x.shape[axis]].movedim(-1, axis)
    if not return_scale:
        return result
    scale = torch.where(peak == 0, 1.0, scale)
    return result, scale.reshape(*moved.shape[:-1], moved.shape[-1] // 32)


def quantize_mxfp4_cuda(x, *, scale_rule="floor", axis=-1, return_scale=False):
    """Run fused OCP floor, DAS, three-scale das-opt, or two-scale naive QDQ.

    Supports FP32, BF16 and FP16. Zero blocks report unit scale. Blocks
    containing non-finite inputs report NaN scale and all-NaN output.
    """
    if not x.is_cuda:
        raise TypeError("MXFP4 CUDA QDQ expects a CUDA tensor")
    moved = _padded_rows(x, scale_rule, axis)
    output = torch.empty_like(moved)
    scale_codes = torch.empty(moved.numel() // 32, dtype=torch.int32, device=x.device) if return_scale else None
    with torch.cuda.device(x.device):
        status = _library()(
            moved.data_ptr(), output.data_ptr(), moved.numel(), _MODES[scale_rule], _DTYPES[x.dtype],
            torch.cuda.current_stream(x.device).cuda_stream,
            scale_codes.data_ptr() if scale_codes is not None else None,
        )
    if status:
        raise RuntimeError(f"MXFP4 CUDA launch failed with CUDA error {status}")
    result = output[..., :x.shape[axis]].movedim(-1, axis)
    if not return_scale:
        return result
    scales = 2.0 ** scale_codes.float()
    scales = torch.where(scale_codes == 128, torch.full_like(scales, float("nan")), scales)
    scales = scales.reshape(*moved.shape[:-1], moved.shape[-1] // 32)
    return result, scales


def quantize_mxfp4_das(x, *, axis=-1, return_scale=False):
    return quantize_mxfp4_cuda(x, scale_rule="das", axis=axis, return_scale=return_scale)


def quantize_mxfp4_naive_mse(x, *, axis=-1, return_scale=False):
    """Quantize both OCP candidate scales and return the lower-MSE result."""
    return quantize_mxfp4_cuda(x, scale_rule="naive", axis=axis, return_scale=return_scale)
