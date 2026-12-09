#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "add_rms_norm_row.cuh"
#include "dependent_launch.cuh"
#include "fp8_e4m3_token_quantization.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "rms_norm_vectors.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

struct RowReductionScratch {
    mist::BlockReductionScratch<float> warp_sums_of_squares;
    mist::BlockReductionScratch<float> warp_absolute_maxima;
};

template <std::uint32_t VectorsPerThread>
__device__ void add_rms_norm_and_quantize_fp8_e4m3_row(
    const mist::AddRmsNormRowsOperands& operands,
    RowReductionScratch& scratch,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales)
{
    using CodeVector = __nv_fp8_e4m3[mist::rms_norm_columns_per_vector];

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    const mist::ThreadNormalizedVectors<VectorsPerThread> vectors =
        mist::add_rms_norm_row_of_block<VectorsPerThread>(operands, scratch.warp_sums_of_squares);
    float absolute_maximum = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        if (mist::rms_norm_first_column_at_stride(stride) < operands.column_count) {
#pragma unroll
            for (const __nv_bfloat16 value : vectors.values[stride]) {
                absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(value)));
            }
        }
    }

    const float token_scale = mist::fp8_e4m3_token_scale(mist::block_maximum(absolute_maximum, scratch.warp_absolute_maxima));

    if (threadIdx.x == 0) {
        token_scales[blockIdx.x] = token_scale;
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
            CodeVector codes;

#pragma unroll
            for (std::uint32_t element = 0; element < mist::rms_norm_columns_per_vector; ++element) {
                codes[element] = mist::fp8_e4m3_token_code(mist::widened(vectors.values[stride][element]), token_scale);
            }

            std::memcpy(
                __builtin_assume_aligned(code_rows + row_offset + first_column, sizeof(CodeVector)), &codes, sizeof(CodeVector));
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

    mist::dispatch_on_strides_per_thread<mist::rms_norm_max_vectors_per_thread>(
        column_count / mist::rms_norm_columns_per_vector, [&](const auto vectors_per_thread) {
            add_rms_norm_and_quantize_fp8_e4m3_row<decltype(vectors_per_thread)::value>(
                operands, scratch, code_rows, token_scales);
        });
}
