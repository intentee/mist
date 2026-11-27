#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"

extern "C" __global__ void l2_normalize_rows(
    const __nv_bfloat16* const input_rows,
    const mist::Epsilon epsilon,
    const mist::NormalizedRowScale scale,
    const mist::ColumnCount column_count,
    __nv_bfloat16* const output_rows)
{
    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count.value;
    float sum_of_squares = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const float value = __bfloat162float(input_rows[row_offset + column]);

        sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
    }

    const float inverse_norm = __fdiv_rn(
        1.0F,
        __fsqrt_rn(__fadd_rn(mist::block_sum(sum_of_squares, warp_sums), __double2float_rn(epsilon.value))));
    const float row_scale = __double2float_rn(scale.value);

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const float value = __bfloat162float(input_rows[row_offset + column]);

        output_rows[row_offset + column] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inverse_norm), row_scale));
    }
}
