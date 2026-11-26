#pragma once

#include <cstdint>

#include <cuda_bf16.h>

namespace mist {

__device__ inline float widened_weight(const __nv_bfloat16 weight)
{
    return __bfloat162float(weight);
}

__device__ inline float widened_weight(const float weight)
{
    return weight;
}

template <typename Weight>
__device__ inline float linear_dot(
    const __nv_bfloat16* const input_row,
    const Weight* const weight_row,
    const std::uint32_t input_column_count)
{
    float sum = 0.0F;

    for (std::uint32_t input_column = 0; input_column < input_column_count; ++input_column) {
        sum = __fmaf_rn(
            __bfloat162float(input_row[input_column]),
            widened_weight(weight_row[input_column]),
            sum);
    }

    return sum;
}

}
