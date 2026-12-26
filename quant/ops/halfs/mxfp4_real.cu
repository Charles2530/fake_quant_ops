/* Adapted from mit-han-lab/fouroversix, src/fouroversix/csrc/fp4_gemm_sm120.cu
 * dadfad6901d473a734fe71e0b082e70ee993e23a. Same MXFP4 mainloop and epilogue.
 * Use caller-owned buffers, unit alpha and the caller's PyTorch stream.
# MIT License

Copyright (c) 2025 Jack Cook

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "cutlass/cutlass.h"

#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"

#include "cutlass/util/packed_stride.hpp"

using namespace cute;

// Keep this a non-templated function (NVIDIA/cutlass#2478).
extern "C" int mxfp4_gemm(const void* A, const void* B, const void* A_sf, const void* B_sf,
                          void* D, int M, int N, int K, cudaStream_t stream) {
    using ElementA = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementB = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using ElementD = cutlass::bfloat16_t;

    using MmaTileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;

    // C/D matrix configuration
    using ElementC = void;                           // Element type for C matrix operand
    using LayoutATag = cutlass::layout::RowMajor;    // Layout type for A matrix operand
    using LayoutBTag = cutlass::layout::ColumnMajor; // Layout type for B matrix operand
    using LayoutCTag = cutlass::layout::RowMajor;    // Layout type for C matrix operand
    using LayoutDTag = cutlass::layout::RowMajor;    // Layout type for D matrix operand

    constexpr int AlignmentA = 32;
    constexpr int AlignmentB = 32;
    constexpr int AlignmentC = 1;                                           // Memory access granularity/alignment of C matrix in units of elements (up to 16 bytes)
    constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value; // Memory access granularity/alignment of D matrix in units of elements (up to 16 bytes)

    // Kernel functional config
    using ElementAccumulator = float; // Element type for internal accumulation
    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp; // Operator class tag
    using KernelMainloopPolicy = cutlass::gemm::KernelTmaWarpSpecializedCooperative;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass,
        MmaTileShape, ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementAccumulator,
        ElementC, LayoutCTag, AlignmentC,
        ElementD, LayoutDTag, AlignmentD,
        cutlass::epilogue::collective::EpilogueScheduleAuto // Epilogue schedule policy
        >::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        ArchTag, OperatorClass,
        ElementA, LayoutATag, AlignmentA,
        ElementB, LayoutBTag, AlignmentB,
        ElementAccumulator,
        MmaTileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        KernelMainloopPolicy>::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        Shape<int, int, int, int>, // Indicates ProblemShape
        CollectiveMainloop,
        CollectiveEpilogue,
        void>;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    // Reference device GEMM implementation type
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;

    using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFA; // Scale Factor tensors have an interleaved layout. Bring Layout instead of stride.
    using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFB; // Scale Factor tensors have an interleaved layout. Bring Layout instead of stride.

    using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    Gemm gemm;

    // Create stride and layout information for the packed tensors
    StrideA stride_A = cutlass::make_cute_packed_stride(StrideA{}, {M, K, 1});
    StrideB stride_B = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1});
    StrideC stride_C = cutlass::make_cute_packed_stride(StrideC{}, {M, N, 1});
    StrideD stride_D = cutlass::make_cute_packed_stride(StrideD{}, {M, N, 1});

    // Create scale factor layouts
    LayoutSFA layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    LayoutSFB layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));

    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {// Mainloop arguments
         static_cast<typename ElementA::DataType const *>(A), stride_A,
         static_cast<typename ElementB::DataType const *>(B), stride_B,
         static_cast<typename ElementA::ScaleFactorType const *>(A_sf), layout_SFA,
         static_cast<typename ElementB::ScaleFactorType const *>(B_sf), layout_SFB},
        {// Epilogue arguments
         {1.0f, 0.0f},
         nullptr,
         stride_C,
         static_cast<ElementD *>(D),
         stride_D}};
    auto status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) return int(status);
    if (Gemm::get_workspace_size(args) != 0) return -1;
    status = gemm.initialize(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess) return int(status);
    return int(gemm.run(stream));
}
