#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "reductions.cuh"

extern "C" __global__ void l2_normalize_rows(
    const __nv_bfloat16* const input_rows,
    const double epsilon,
    const double scale,
    const std::uint32_t column_count,
    __nv_bfloat16* const output_rows)
{
    __shared__ double warp_sums[mist::threads_per_warp + 1];

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count;
    double sum_of_squares = 0.0;

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const double value = static_cast<double>(__bfloat162float(input_rows[row_offset + column]));

        sum_of_squares = __fma_rn(value, value, sum_of_squares);
    }

    const double inverse_norm =
        __ddiv_rn(1.0, __dsqrt_rn(__dadd_rn(mist::block_sum(sum_of_squares, warp_sums), epsilon)));

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const double value = static_cast<double>(__bfloat162float(input_rows[row_offset + column]));

        output_rows[row_offset + column] =
            __double2bfloat16(__dmul_rn(__dmul_rn(value, inverse_norm), scale));
    }
}
