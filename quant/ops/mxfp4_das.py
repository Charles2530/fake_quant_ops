"""MXFP4 B32 QDQ and the shared CUDA extension loader."""
import ctypes
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

_DTYPES = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_MODES = {"floor": 0, "das": 1, "naive": 2, "das-opt": 3}


def _build_cuda(name, arch, flags=(), dependencies=(), link=()):
    from filelock import FileLock
    from torch.utils.cpp_extension import CUDA_HOME, get_default_build_root

    if CUDA_HOME is None:
        raise RuntimeError("DAS CUDA requires a CUDA toolkit")
    source = Path(__file__).parent / (name + ".cu")
    name = source.stem
    nvcc = Path(CUDA_HOME) / "bin/nvcc"
    digest = hashlib.sha256(source.read_bytes())
    digest.update(str((flags, link, nvcc, nvcc.stat().st_mtime_ns)).encode())
    for path in dependencies:
        digest.update(path.read_bytes())
    cache = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
    root = cache / f"fake_quant_ops_{name}_{digest.hexdigest()[:16]}_sm{arch}"
    root.mkdir(parents=True, exist_ok=True)
    library = root / f"{name}.so"
    if library.is_file():
        return library

    # Ranks can share a cold cache on their first distributed forward.
    with FileLock(str(library) + ".lock"):
        if library.is_file():
            return library
        temporary = root / f"{name}.{os.getpid()}.tmp.so"
        command = [
            str(nvcc), "-std=c++17", "-O3", "--ftz=false", "--fmad=false",
            f"-arch=sm_{arch}", *flags, "-shared", "-Xcompiler", "-fPIC",
            str(source), *link, "-o", str(temporary),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            os.replace(temporary, library)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{name} CUDA compilation failed:\n{error.stderr}") from error
        finally:
            temporary.unlink(missing_ok=True)
    return library


@lru_cache(maxsize=1)
def _library():
    major, minor = torch.cuda.get_device_capability()
    library = _build_cuda("mxfp4_das", f"{major}{minor}")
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
    # Use the same OCP base for every candidate set, including the FP32
    # value immediately below a power of two where log2 can round up.
    exponent = (peak.view(torch.int32) >> 23) - 129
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
        if scale_rule in ("das", "das-opt"):
            score = _das_score_sum if x.dtype == torch.float32 else _das_score_sum_16
            if compile_score:
                score = _compiled_score(score)
            limit = 13 if x.dtype == torch.float16 else 125
            # Only the FP32 rounding correction can favor doubling below 7s.
            fits = exponent < limit
            if x.dtype == torch.float32:
                fits = fits | (peak < 7 * scale)
            if scale_rule == "das":
                factor = torch.where(fits & (score(normalized) < 0), 2., 1.)
            elif x.dtype == torch.float32:
                # The predecessor of 0.25 can favor 2s even below 7s.
                # Compare both gains in units of s**2, including ties.
                upper, lower = score(torch.stack((normalized, 2 * normalized))).unbind()
                half = (exponent > -127) & (lower > 0) & (lower >= -4 * upper)
                factor = torch.where(half, .5, torch.where(fits & (upper < 0), 2., 1.))
            else:
                # At most one adjacent pair can improve upon the base.
                low = (exponent > -127) & (peak < 4.46875 * scale)
                diff = score(normalized * torch.where(low, 2., 1.))
                double = ~low & fits & (diff < 0)
                factor = torch.where(low & (diff > 0), .5, torch.where(double, 2., 1.))
            scale = scale * factor
            normalized = blocks / scale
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
