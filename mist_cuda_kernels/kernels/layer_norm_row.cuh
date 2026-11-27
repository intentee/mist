#pragma once

#include <cstdint>

#include <cuda_bf16.h>

#include "reductions.cuh"

namespace mist {

__device__ inline double widened_to_double(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
}

__device__ inline double widened_to_double(const float value)
{
    return static_cast<double>(value);
}

template <typename Input>
__device__ inline void layer_norm_row(
    const Input* const input_rows,
    const float* const weight,
    const float* const bias,
    const double epsilon,
    const std::uint32_t column_count,
    float* const output_rows)
{
    __shared__ double warp_sums[threads_per_warp + 1];

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count;
    const double width = static_cast<double>(column_count);
    double sum = 0.0;

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        sum = __dadd_rn(sum, widened_to_double(input_rows[row_offset + column]));
    }

    const double mean = __ddiv_rn(block_sum(sum, warp_sums), width);
    double sum_of_squares = 0.0;

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const double centered = __dsub_rn(widened_to_double(input_rows[row_offset + column]), mean);

        sum_of_squares = __dadd_rn(sum_of_squares, __dmul_rn(centered, centered));
    }

    const double inverse_deviation = __drcp_rn(
        __dsqrt_rn(__dadd_rn(__ddiv_rn(block_sum(sum_of_squares, warp_sums), width), epsilon)));

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const double centered = __dsub_rn(widened_to_double(input_rows[row_offset + column]), mean);

        output_rows[row_offset + column] = __double2float_rn(__fma_rn(
            __dmul_rn(centered, inverse_deviation),
            static_cast<double>(weight[column]),
            static_cast<double>(bias[column])));
    }
}

}
