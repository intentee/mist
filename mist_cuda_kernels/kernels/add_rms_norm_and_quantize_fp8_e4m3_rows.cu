#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "add_rms_norm_row.cuh"
#include "fp8_e4m3_token_quantization.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

extern "C" __global__ void add_rms_norm_and_quantize_fp8_e4m3_rows(
    const mist::ResidualRows<const __nv_bfloat16> residual_rows,
    const mist::BranchRows<const __nv_bfloat16> branch_rows,
    const float* const norm_scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::SumRows<__nv_bfloat16> sum_rows,
    const mist::NormalizedRows<__nv_bfloat16> normalized_rows,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ mist::BlockReductionScratch<float> warp_maxima;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count;
    float absolute_maximum = 0.0F;

    mist::add_rms_norm_row_of_block(
        mist::AddRmsNormRowsOperands {residual_rows, branch_rows, norm_scale, epsilon, column_count, sum_rows, normalized_rows},
        warp_sums,
        [&](const __nv_bfloat16 normalized) { absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(normalized))); });

    const float token_scale = mist::fp8_e4m3_token_scale(mist::block_maximum(absolute_maximum, warp_maxima));

    if (threadIdx.x == 0) {
        token_scales[blockIdx.x] = token_scale;
    }

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        code_rows[row_offset + column] =
            mist::fp8_e4m3_token_code(mist::widened(normalized_rows.elements[row_offset + column]), token_scale);
    }
}
