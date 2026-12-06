#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "add_rms_norm_row.cuh"
#include "dependent_launch.cuh"
#include "fp8_e4m3_token_quantization.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

struct RowReductionScratch {
    mist::BlockReductionScratch<float> warp_sums_of_squares;
    mist::BlockReductionScratch<float> warp_absolute_maxima;
};

template <std::uint32_t ColumnsPerThread>
__device__ void add_rms_norm_and_quantize_fp8_e4m3_row(
    const mist::AddRmsNormRowsOperands& operands,
    RowReductionScratch& scratch,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    const mist::ThreadNormalizedColumns<ColumnsPerThread> columns =
        mist::add_rms_norm_row_of_block<ColumnsPerThread>(operands, scratch.warp_sums_of_squares);
    float absolute_maximum = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        if (mist::thread_item_at_stride(stride) < operands.column_count) {
            absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(columns.values[stride])));
        }
    }

    const float token_scale = mist::fp8_e4m3_token_scale(mist::block_maximum(absolute_maximum, scratch.warp_absolute_maxima));

    if (threadIdx.x == 0) {
        token_scales[blockIdx.x] = token_scale;
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        const std::uint32_t column = mist::thread_item_at_stride(stride);

        if (column < operands.column_count) {
            code_rows[row_offset + column] =
                mist::fp8_e4m3_token_code(mist::widened(columns.values[stride]), token_scale);
        }
    }
}

}

extern "C" __global__ void add_rms_norm_and_quantize_fp8_e4m3_rows(
    const mist::ResidualRows<const __nv_bfloat16> residual_rows,
    const mist::BranchRows<const __nv_bfloat16> branch_rows,
    const float* const norm_scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::SumRows<__nv_bfloat16> sum_rows,
    const mist::NormalizedRows<__nv_bfloat16> normalized_rows,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ RowReductionScratch scratch;

    const mist::AddRmsNormRowsOperands operands {
        residual_rows, branch_rows, norm_scale, epsilon, column_count, sum_rows, normalized_rows};

    mist::dispatch_on_strides_per_thread<mist::add_rms_norm_max_columns_per_thread>(column_count, [&](const auto columns_per_thread) {
        add_rms_norm_and_quantize_fp8_e4m3_row<decltype(columns_per_thread)::value>(
            operands, scratch, code_rows, token_scales);
    });
}
