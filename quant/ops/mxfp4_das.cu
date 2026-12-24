// FP32/BF16/FP16 input -> same-dtype B32 fake quantization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <type_traits>

namespace {
constexpr int LANES = 4, ELEMENTS = 8, THREADS = 256;
enum ScaleRule { OCP_FLOOR = 0, DAS = 1, DIRECT_MSE = 2, DAS_OPT = 3 };

// Four lanes process one B32. A contiguous slice may start at a nonzero
// storage offset, so allow scalar accesses for unaligned data pointers.
template <typename T>
struct alignas(16) Pack {
  T values[ELEMENTS];
};

template <typename T>
__device__ __forceinline__ Pack<T> load_pack(const T* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
    return *reinterpret_cast<const Pack<T>*>(src);
  }
  Pack<T> data;
  #pragma unroll
  for (int j = 0; j < ELEMENTS; ++j) data.values[j] = src[j];
  return data;
}

template <typename T>
__device__ __forceinline__ void store_pack(T* dst, const Pack<T>& data) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    *reinterpret_cast<Pack<T>*>(dst) = data;
    return;
  }
  #pragma unroll
  for (int j = 0; j < ELEMENTS; ++j) dst[j] = data.values[j];
}

template <typename T, bool opt = false>
__device__ __forceinline__ float native_code(float z) {
  const float a = fabsf(z);
  if constexpr (opt && std::is_same_v<T, float>) {
    // Above 1, round directly to the leading mantissa bit. Below 1,
    // retain the project's FP32 half-step rounding, including its ties.
    const unsigned bits = (__float_as_uint(a) + 0x00200000u) & 0xffc00000u;
    const float small = floorf(__fmaf_rn(2.f, a, .5f)) * .5f;
    const float rounded = a < 1.f ? small : fminf(6.f, __uint_as_float(bits));
    return z == 0.f ? 0.f : copysignf(rounded, z);
  }
  if constexpr (!std::is_same_v<T, float>) {
    // Move the 0.5-spaced subnormal interval into [1, 2). For a 16-bit
    // source this preserves every midpoint. Add half a step, then keep
    // the exponent and the leading mantissa bit (E2M1, ties away).
    const float offset = a < 1.f ? 1.f : 0.f;
    const unsigned bits = __float_as_uint(a + offset);
    const float rounded = __uint_as_float((bits + 0x00200000u) & 0xffc00000u) - offset;
    if constexpr (opt) return copysignf(fminf(6.f, rounded), z);
    return z == 0.f ? 0.f : copysignf(fminf(6.f, rounded), z);
  }
  const float step = a < 2.f ? .5f : (a < 4.f ? 1.f : 2.f);
  const float inverse_step = a < 2.f ? 2.f : (a < 4.f ? 1.f : .5f);
  const float rounded = floorf(__fadd_rn(__fmul_rn(a, inverse_step), .5f));
  const float value = fminf(6.f, rounded * step);
  return z == 0.f ? 0.f : copysignf(value, z);
}

template <typename T>
__device__ __forceinline__ float score(float z) {
  const float u = fabsf(z);
  if constexpr (!std::is_same_v<T, float>) {
    // Both triangles can be folded exactly on the BF16/FP16 input grid.
    const float cost = fmaxf(0.f, .25f - fabsf(fabsf(u - 1.f) - .5f));
    return __fmaf_rn(-4.f, fmaxf(0.f, u - 7.f), cost);
  }
  // The nonzero costs are exact FP32 differences on [0.25, 0.75],
  // [1.25, 1.75] and [7, 8]. Widen before summing across the block.
  const float cost = fmaxf(0.f, .25f - fabsf(u - .5f))
                   + fmaxf(0.f, .25f - fabsf(u - 1.5f));
  const float gain = 4.f * fmaxf(0.f, u - 7.f);
  // FP32 (+0.5).floor rounds up at these two immediate predecessors.
  if (__float_as_uint(u) == 0x3e7fffffu) return u - .25f;
  if (__float_as_uint(u) == 0x3effffffu) return .75f - u;
  return cost - gain;
}

template <typename T>
__device__ __forceinline__ auto block_score(const float (&z)[ELEMENTS], unsigned mask, float factor = 1.f) {
  // On the 16-bit grid the 32 terms are multiples of 2^-12 with
  // magnitude < 8. Widen FP32 scores before the reduction.
  std::conditional_t<std::is_same_v<T, float>, double, float> diff = 0;
  #pragma unroll
  for (int j = 0; j < ELEMENTS; ++j) diff += score<T>(z[j] * factor);
  #pragma unroll
  for (int d = LANES / 2; d; d >>= 1) {
    diff += __shfl_xor_sync(mask, diff, d, LANES);
  }
  return diff;
}

template <typename T, ScaleRule MODE>
__global__ void quantize_fp(const T* __restrict__ x, T* __restrict__ y, int64_t n, int* scales) {
  const int64_t vector = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t first = vector * ELEMENTS;
  if (first >= n) return;

  const unsigned mask = ((1u << LANES) - 1) << (threadIdx.x & (32 - LANES));
  const int64_t block = vector / LANES;
  const bool leader = (threadIdx.x % LANES) == 0;
  const Pack<T> input = load_pack(x + first);
  Pack<T> output;
  float values[ELEMENTS], peak = 0.f;
  unsigned nonfinite = 0;
  unsigned peak_bits = 0;
  #pragma unroll
  for (int j = 0; j < ELEMENTS; ++j) {
    values[j] = float(input.values[j]);
    if constexpr (MODE == DAS_OPT) {
      // Unsigned IEEE magnitudes order Inf and NaN above every finite
      // input. One max reduction therefore also detects nonfinite blocks.
      peak_bits = max(peak_bits, __float_as_uint(values[j]) & 0x7fffffffu);
    } else {
      peak = fmaxf(peak, fabsf(values[j]));
      nonfinite |= !isfinite(values[j]);
    }
  }
  #pragma unroll
  for (int d = LANES / 2; d; d >>= 1) {
    if constexpr (MODE == DAS_OPT) {
      peak_bits = max(peak_bits, __shfl_xor_sync(mask, peak_bits, d, LANES));
    } else {
      peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, LANES));
      nonfinite |= __shfl_xor_sync(mask, nonfinite, d, LANES);
    }
  }
  if constexpr (MODE == DAS_OPT) {
    peak = __uint_as_float(peak_bits);
    nonfinite = peak_bits >= 0x7f800000u;
  }
  if (nonfinite) {
    #pragma unroll
    for (int j = 0; j < ELEMENTS; ++j) output.values[j] = T(NAN);
    store_pack(y + first, output);
    if (scales && leader) scales[block] = 128;
    return;
  }

  // Only FP32 inputs can be close enough to a power of two for log2f
  // rounding to change the exponent. Subnormal peaks clamp to e = -127.
  constexpr bool fp32 = std::is_same_v<T, float>;
  const int peak_exp = fp32 && MODE != DAS_OPT
      ? int(floorf(log2f(fmaxf(peak, FLT_MIN))))
      : int(__float_as_uint(peak) >> 23) - 127;
  // The other 31 elements can save at most 31/16 at half scale.
  // Only 2*m-7 < 31/16 permits a strict improvement. Start at the
  // finer candidate so the same normalization and score serve both pairs.
  const int base = max(-127, peak_exp - 2);
  // m = 4 * (1 + mantissa / 2^23), so m < 143/32 iff mantissa < 15 * 2^16.
  // The FP32 predecessor of 0.5 can contribute slightly more than 1/4.
  // Include the endpoint for FP32. The next m increases the peak cost
  // by 2^-20, more than all 31 possible rounding corrections combined.
  const bool lower_pair = MODE == DAS_OPT && base > -127 &&
                          (peak_bits & 0x007fffffu) < (15u << 16) + int(fp32);
  const int e = base - int(lower_pair);
  // exp2f(-127) can miss by one subnormal ULP. Construct both powers
  // exactly. For -127 <= e <= 126, the reciprocal is always normal.
  const float s = e == -127 ? 0x1p-127f : __int_as_float((e + 127) << 23);
  const float inv_s = __int_as_float((127 - e) << 23);
  float z[ELEMENTS];
  #pragma unroll
  for (int j = 0; j < ELEMENTS; ++j) z[j] = __fmul_rn(values[j], inv_s);

  int shift = 0;
  if constexpr (MODE == DIRECT_MSE) {
    // Compare both reconstructions after casting to the output dtype.
    T fine_values[ELEMENTS], coarse_values[ELEMENTS];
    double fine_sse = 0., coarse_sse = 0.;
    #pragma unroll
    for (int j = 0; j < ELEMENTS; ++j) {
      const float coarse_z = __fmul_rn(values[j], inv_s * .5f);
      fine_values[j] = T(__fmul_rn(native_code<T>(z[j]), s));
      coarse_values[j] = T(__fmul_rn(native_code<T>(coarse_z), 2.f * s));
      const double fine_error = double(values[j]) - float(fine_values[j]);
      const double coarse_error = double(values[j]) - float(coarse_values[j]);
      fine_sse += fine_error * fine_error;
      coarse_sse += coarse_error * coarse_error;
    }
    #pragma unroll
    for (int d = LANES / 2; d; d >>= 1) {
      fine_sse += __shfl_xor_sync(mask, fine_sse, d, LANES);
      coarse_sse += __shfl_xor_sync(mask, coarse_sse, d, LANES);
    }
    // Both MSEs have denominator 32. Strict comparison keeps s on ties.
    shift = coarse_sse < fine_sse;
    #pragma unroll
    for (int j = 0; j < ELEMENTS; ++j) {
      output.values[j] = shift ? coarse_values[j] : fine_values[j];
    }
  } else {
    if constexpr (MODE == DAS || MODE == DAS_OPT) {
      // A 16-bit block can benefit only above 7s, where 8s must fit.
      // FP32 also needs the two rounding corrections in score().
      constexpr int limit = std::is_same<T, __half>::value ? 13 : 125;
      if (fp32 || (peak > 7.f * s && e < limit)) {
        const auto diff = block_score<T>(z, mask);
        // In the lower pair the original scale is the coarse candidate.
        shift = lower_pair ? diff <= 0 : diff < 0;
        if constexpr (fp32) {
          shift = shift && (e < limit || (e == limit && peak < 7.f * s));
          if constexpr (MODE == DAS_OPT) {
            // In the lower pair only the predecessor of 0.25 at the
            // original scale can favor 2s. Here z is in units of s/2.
            bool predecessor = false;
            #pragma unroll
            for (int j = 0; j < ELEMENTS; ++j) {
              predecessor |= __float_as_uint(fabsf(z[j])) == 0x3effffffu;
            }
            if (lower_pair && __any_sync(mask, predecessor)) {
              const double upper_gain = -4. * block_score<T>(z, mask, .5f);
              if (upper_gain > 0 && upper_gain > diff) shift = 2;
            }
          }
        }
      }
    }
    const float selected = shift == 2 ? 4.f * s : (shift ? 2.f * s : s);
    const float adjust = shift == 2 ? .25f : (shift ? .5f : 1.f);
    #pragma unroll
    for (int j = 0; j < ELEMENTS; ++j) {
      const float code = native_code<T, MODE == DAS_OPT>(z[j] * adjust);
      output.values[j] = T(__fmul_rn(code, selected));
    }
  }
  store_pack(y + first, output);
  if (scales && leader) scales[block] = peak == 0.f ? 0 : e + shift;
}

template <typename T>
int invoke(const void* x, void* y, int64_t n, int mode, cudaStream_t stream, int* scales) {
  const int grid = (n / ELEMENTS + THREADS - 1) / THREADS;
  const auto* input = static_cast<const T*>(x);
  auto* output = static_cast<T*>(y);
  if (mode == OCP_FLOOR) {
    quantize_fp<T, OCP_FLOOR><<<grid, THREADS, 0, stream>>>(input, output, n, scales);
  } else if (mode == DAS) {
    quantize_fp<T, DAS><<<grid, THREADS, 0, stream>>>(input, output, n, scales);
  } else if (mode == DAS_OPT) {
    quantize_fp<T, DAS_OPT><<<grid, THREADS, 0, stream>>>(input, output, n, scales);
  } else if (mode == DIRECT_MSE) {
    quantize_fp<T, DIRECT_MSE><<<grid, THREADS, 0, stream>>>(input, output, n, scales);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" int mxfp4_fp_qdq(const void* x, void* y, int64_t n, int mode, int dtype,
                            cudaStream_t stream, int* scales) {
  if (n == 0) return cudaSuccess;
  if (n < 0 || n % 32 || !x || !y) return cudaErrorInvalidValue;
  if (dtype == 0) return invoke<float>(x, y, n, mode, stream, scales);
  if (dtype == 1) return invoke<__nv_bfloat16>(x, y, n, mode, stream, scales);
  if (dtype == 2) return invoke<__half>(x, y, n, mode, stream, scales);
  return cudaErrorInvalidValue;
}
