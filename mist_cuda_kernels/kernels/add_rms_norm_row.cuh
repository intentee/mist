#ifndef MIST_ADD_RMS_NORM_ROW_CUH
#define MIST_ADD_RMS_NORM_ROW_CUH

#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>

#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace mist {

constexpr std::uint32_t add_rms_norm_max_columns_per_thread = MIST_ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD;

struct AddRmsNormRowsOperands {
    ResidualRows<const __nv_bfloat16> residual_rows;
    BranchRows<const __nv_bfloat16> branch_rows;
    const float* norm_scale;
    double epsilon;
    std::uint32_t column_count;
    SumRows<__nv_bfloat16> sum_rows;
    NormalizedRows<__nv_bfloat16> normalized_rows;
};

template <std::uint32_t ColumnsPerThread>
struct ThreadNormalizedColumns {
    __nv_bfloat16 values[ColumnsPerThread];
};

__device__ inline std::uint32_t thread_column_at_stride(const std::uint32_t stride)
{
    return threadIdx.x + (stride * blockDim.x);
}

template <std::uint32_t ColumnsPerThread = add_rms_norm_max_columns_per_thread, typename Body>
__device__ inline void dispatch_on_columns_per_thread(const std::uint32_t column_count, const Body body)
{
    if constexpr (ColumnsPerThread > 1) {
        if (column_count <= (ColumnsPerThread - 1) * blockDim.x) {
            dispatch_on_columns_per_thread<ColumnsPerThread - 1>(column_count, body);

            return;
        }
    }

    body(std::integral_constant<std::uint32_t, ColumnsPerThread> {});
}

template <std::uint32_t ColumnsPerThread>
__device__ inline ThreadNormalizedColumns<ColumnsPerThread> add_rms_norm_row_of_block(
    const AddRmsNormRowsOperands& operands,
    BlockReductionScratch<float>& warp_sums)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    float norm_scales[ColumnsPerThread] {};
    __nv_bfloat16 residuals[ColumnsPerThread] {};
    __nv_bfloat16 branches[ColumnsPerThread] {};
    float sums[ColumnsPerThread] {};
    float sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        const std::uint32_t column = thread_column_at_stride(stride);

        if (column < operands.column_count) {
            norm_scales[stride] = operands.norm_scale[column];
            residuals[stride] = operands.residual_rows.elements[row_offset + column];
            branches[stride] = operands.branch_rows.elements[row_offset + column];
        }
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        const std::uint32_t column = thread_column_at_stride(stride);

        if (column < operands.column_count) {
            const __nv_bfloat16 sum =
                __float2bfloat16_rn(__fadd_rn(widened(residuals[stride]), widened(branches[stride])));

            sums[stride] = widened(sum);
            operands.sum_rows.elements[row_offset + column] = sum;
            sum_of_squares = __fmaf_rn(sums[stride], sums[stride], sum_of_squares);
        }
    }

    const float inverse_root_mean_square = mist::inverse_root_mean_square(
        block_sum(sum_of_squares, warp_sums), operands.column_count, operands.epsilon);
    ThreadNormalizedColumns<ColumnsPerThread> columns {};

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        const std::uint32_t column = thread_column_at_stride(stride);

        if (column < operands.column_count) {
            columns.values[stride] = __float2bfloat16_rn(
                __fmul_rn(__fmul_rn(sums[stride], inverse_root_mean_square), norm_scales[stride]));
            operands.normalized_rows.elements[row_offset + column] = columns.values[stride];
        }
    }

    return columns;
}

}

#endif
