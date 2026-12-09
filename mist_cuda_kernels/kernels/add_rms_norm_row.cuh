#ifndef MIST_ADD_RMS_NORM_ROW_CUH
#define MIST_ADD_RMS_NORM_ROW_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_types.h>

#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "rms_norm_vectors.cuh"
#include "widening.cuh"

namespace mist {

struct AddRmsNormRowsOperands {
    ResidualRows<const __nv_bfloat16> residual_rows;
    BranchRows<const __nv_bfloat16> branch_rows;
    const float* norm_scale;
    double epsilon;
    std::uint32_t column_count;
    SumRows<__nv_bfloat16> sum_rows;
    NormalizedRows<__nv_bfloat16> normalized_rows;
};

template <std::uint32_t VectorsPerThread>
struct ThreadNormalizedVectors {
    RmsNormBf16Vector values[VectorsPerThread];
};

template <std::uint32_t VectorsPerThread>
__device__ inline ThreadNormalizedVectors<VectorsPerThread> add_rms_norm_row_of_block(
    const AddRmsNormRowsOperands& operands,
    BlockReductionScratch<float>& warp_sums)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    RmsNormScaleVector norm_scales[VectorsPerThread] {};
    RmsNormBf16Vector residuals[VectorsPerThread] {};
    RmsNormBf16Vector branches[VectorsPerThread] {};
    RmsNormScaleVector sums[VectorsPerThread] {};
    float sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
            std::memcpy(
                &norm_scales[stride],
                __builtin_assume_aligned(operands.norm_scale + first_column, sizeof(uint4)),
                sizeof(RmsNormScaleVector));
            std::memcpy(
                &residuals[stride],
                __builtin_assume_aligned(operands.residual_rows.elements + row_offset + first_column, sizeof(uint4)),
                sizeof(RmsNormBf16Vector));
            std::memcpy(
                &branches[stride],
                __builtin_assume_aligned(operands.branch_rows.elements + row_offset + first_column, sizeof(uint4)),
                sizeof(RmsNormBf16Vector));
        }
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
            RmsNormBf16Vector sum_vector;

#pragma unroll
            for (std::uint32_t element = 0; element < rms_norm_columns_per_vector; ++element) {
                sum_vector[element] = __float2bfloat16_rn(
                    __fadd_rn(widened(residuals[stride][element]), widened(branches[stride][element])));
                sums[stride][element] = widened(sum_vector[element]);
                sum_of_squares = __fmaf_rn(sums[stride][element], sums[stride][element], sum_of_squares);
            }

            std::memcpy(
                __builtin_assume_aligned(operands.sum_rows.elements + row_offset + first_column, sizeof(uint4)),
                &sum_vector,
                sizeof(RmsNormBf16Vector));
        }
    }

    const float inverse_root_mean_square = mist::inverse_root_mean_square(
        block_sum(sum_of_squares, warp_sums), operands.column_count, operands.epsilon);
    ThreadNormalizedVectors<VectorsPerThread> vectors {};

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
#pragma unroll
            for (std::uint32_t element = 0; element < rms_norm_columns_per_vector; ++element) {
                vectors.values[stride][element] = __float2bfloat16_rn(__fmul_rn(
                    __fmul_rn(sums[stride][element], inverse_root_mean_square), norm_scales[stride][element]));
            }

            std::memcpy(
                __builtin_assume_aligned(operands.normalized_rows.elements + row_offset + first_column, sizeof(uint4)),
                &vectors.values[stride],
                sizeof(RmsNormBf16Vector));
        }
    }

    return vectors;
}

}

#endif
