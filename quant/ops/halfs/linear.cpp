// Single dispatcher call for packing both operands and launching the SM120 GEMM.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

extern "C" int mxfp4_pack(const void*, void*, int*, int, int, int, int, bool, cudaStream_t);
extern "C" int mxfp4_gemm(const void*, const void*, const void*, const void*, void*, int, int, int, cudaStream_t);

namespace {
using at::Tensor;

int padded(int64_t size) {
  TORCH_CHECK(size >= 0 && size <= INT_MAX - 127, "Invalid MXFP4 dimension");
  return (size + 127) / 128 * 128;
}

std::tuple<Tensor, Tensor> pack(Tensor x, int64_t mode) {
  TORCH_CHECK(mode >= 0 && mode <= 3, "Invalid MXFP4 scale rule");
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "Expected a CUDA matrix");
  const c10::cuda::CUDAGuard guard(x.device());
  const int rows = padded(x.size(0)), k = padded(x.size(1));
  TORCH_CHECK(rows && k && int64_t(rows) * k / 1024 <= INT_MAX, "Invalid MXFP4 matrix size");
  const bool transpose = x.stride(0) == 1 && x.stride(1) == x.size(0);
  if (!transpose) x = x.contiguous();
  const int dtype = x.scalar_type() == at::kFloat ? 0 : x.scalar_type() == at::kBFloat16 ? 1 : 2;
  TORCH_CHECK(dtype != 2 || x.scalar_type() == at::kHalf, "Expected FP32, BF16 or FP16");
  const auto options = x.options().dtype(at::kByte);
  auto data = at::empty({rows, k / 2}, options);
  auto scales = at::empty({rows, k / 32}, options);
  const int status = mxfp4_pack(x.data_ptr(), data.data_ptr(), static_cast<int*>(scales.data_ptr()),
      x.size(0), x.size(1), mode, dtype, transpose, c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(!status, "MXFP4 pack failed with CUDA status ", status);
  return {data, scales};
}

Tensor linear(const Tensor& a, const Tensor& b, int64_t mode, const std::optional<Tensor>& bias) {
  TORCH_CHECK(!at::GradMode::is_enabled() || !(a.requires_grad() || b.requires_grad()),
              "Use QATLinear for training with packed MXFP4");
  TORCH_CHECK(a.is_cuda() && a.device() == b.device(), "Expected operands on the same CUDA device");
  TORCH_CHECK(a.dim() >= 1 && b.dim() == 2 && a.size(-1) == b.size(1), "Expected A[..., K] and B[N, K]");
  const c10::cuda::CUDAGuard guard(a.device());
  auto shape = a.sizes().vec();
  shape.back() = b.size(0);
  const auto options = a.options().dtype(at::kBFloat16);
  Tensor result;
  if (!a.numel() || !b.numel()) {
    result = at::zeros(shape, options);
  } else {
    const auto m = a.numel() / a.size(-1);
    auto [x, sx] = pack(a.reshape({m, a.size(-1)}), mode);
    auto [w, sw] = pack(b, mode);
    auto out = at::empty({x.size(0), w.size(0)}, options);
    const int status = mxfp4_gemm(x.data_ptr(), w.data_ptr(), sx.data_ptr(), sw.data_ptr(),
        out.data_ptr(), x.size(0), w.size(0), x.size(1) * 2, c10::cuda::getCurrentCUDAStream());
    TORCH_CHECK(!status, "Half-S SM120 MXFP4 GEMM failed with CUTLASS status ", status);
    result = out.narrow(0, 0, m).narrow(1, 0, b.size(0)).view(shape);
  }
  if (bias) result.add_(bias->to(at::kBFloat16));
  return result;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(halfs_mxfp4, m) {
  m.def("pack", &pack);
  m.def("linear", &linear);
}
