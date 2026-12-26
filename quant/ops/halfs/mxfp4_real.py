"""SM120 MXFP4 Linear using the fouroversix block-scaled Tensor Core GEMM."""
import os
from functools import lru_cache
from pathlib import Path

import torch

from ..mxfp4_das import _MODES, _build_cuda


@lru_cache(maxsize=1)
def _ops():
    from torch.utils.cpp_extension import include_paths, library_paths

    checkout = os.environ.get("CUTLASS_PATH")
    if checkout:
        root = Path(checkout).expanduser().resolve()
    else:
        # Typical deployment: <workspace>/<project>/fake_quant_ops.
        repo = Path(__file__).resolve().parents[3]
        root = repo.parent.parent / "cutlass"
    version = root / "include/cutlass/version.h"
    if not version.is_file():
        raise RuntimeError("Set CUTLASS_PATH to a CUTLASS checkout with SM120 support (tested with 4.8.0)")
    flags = ("--expt-relaxed-constexpr", f"-I{root}/include", f"-I{root}/tools/util/include")
    gemm = _build_cuda("halfs/mxfp4_real", "120a", flags, (version,))
    wrapper = Path(__file__).with_name("linear.cpp")
    flags = (
        "-DMXFP4_PACK",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        *(f"-I{path}" for path in include_paths()),
    )
    link = (
        str(wrapper), str(gemm), *(f"-L{path}" for path in library_paths()),
        "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda",
    )
    dependencies = (wrapper, Path(torch.__file__).with_name("version.py"))
    library = _build_cuda("mxfp4_das", "120a", flags, dependencies, link)
    torch.ops.load_library(str(library))
    return torch.ops.halfs_mxfp4


def mxfp4_linear(a, b, rule, bias=None):
    if not a.is_cuda or torch.cuda.get_device_capability(a.device) != (12, 0):
        raise RuntimeError("Real MXFP4 requires an SM120 CUDA device")
    return _ops().linear(a, b, _MODES[rule], bias)
