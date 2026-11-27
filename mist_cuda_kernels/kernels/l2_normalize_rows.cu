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
    __shared__ mist::BlockReductionScratch<double> warp_sums;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count.value;
    double sum_of_squares = 0.0;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const auto value = static_cast<double>(__bfloat162float(input_rows[row_offset + column]));

        sum_of_squares = __fma_rn(value, value, sum_of_squares);
    }

    const double inverse_norm =
        __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(mist::block_sum(sum_of_squares, warp_sums), epsilon.value)));

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const auto value = static_cast<double>(__bfloat162float(input_rows[row_offset + column]));

        output_rows[row_offset + column] =
            __double2bfloat16(__dmul_rn(__dmul_rn(value, inverse_norm), scale.value));
    }
}
