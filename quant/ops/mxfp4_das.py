"""CUDA MXFP4 B32 fake quantization with the exact two-scale DAS choice."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F


_DTYPES = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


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


def quantize_mxfp4_cuda(x, *, scale_rule="floor", axis=-1, return_scale=False):
    """Run CUDA OCP (`floor`) or DAS QDQ in the input dtype without host sync.

    Supports FP32, BF16 and FP16. The selected scale is returned when asked;
    a non-finite block reports a NaN scale, matching its all-NaN output.
    """
    if not x.is_cuda or x.dtype not in _DTYPES:
        raise TypeError("MXFP4 CUDA QDQ expects a CUDA FP32, BF16, or FP16 tensor")
    if scale_rule not in {"floor", "das"}:
        raise ValueError("CUDA MXFP4 QDQ supports only OCP floor and DAS")
    if x.ndim == 0:
        raise ValueError("DAS requires a tensor with a quantization axis")
    axis %= x.ndim
    moved = x.detach().movedim(axis, -1)
    valid_k = moved.shape[-1]
    padding = -valid_k % 32
    if padding:
        moved = F.pad(moved, (0, padding))
    moved = moved.contiguous()
    output = torch.empty_like(moved)
    scale_codes = torch.empty(moved.numel() // 32, dtype=torch.int32, device=x.device) if return_scale else None
    with torch.cuda.device(x.device):
        status = _library()(
            moved.data_ptr(), output.data_ptr(), moved.numel(), int(scale_rule == "das"), _DTYPES[x.dtype],
            torch.cuda.current_stream(x.device).cuda_stream,
            scale_codes.data_ptr() if scale_codes is not None else None,
        )
    if status:
        raise RuntimeError(f"DAS CUDA launch failed with CUDA error {status}")
    result = output[..., :valid_k].movedim(-1, axis)
    if not return_scale:
        return result
    scales = torch.exp2(scale_codes.float())
    scales = torch.where(scale_codes == 128, torch.full_like(scales, float("nan")), scales)
    scales = scales.reshape(*moved.shape[:-1], moved.shape[-1] // 32)
    return result, scales


def quantize_mxfp4_das(x, *, axis=-1, return_scale=False):
    return quantize_mxfp4_cuda(x, scale_rule="das", axis=axis, return_scale=return_scale)
