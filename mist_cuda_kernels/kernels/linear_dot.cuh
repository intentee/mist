#pragma once

#include <cstdint>

#include <cuda_bf16.h>

namespace mist {

__device__ inline float linear_dot(
    const __nv_bfloat16* const input_row,
    const __nv_bfloat16* const weight_row,
    const std::uint32_t input_column_count)
{
    float sum = 0.0F;

    for (std::uint32_t input_column = 0; input_column < input_column_count; ++input_column) {
        sum = __fmaf_rn(
            __bfloat162float(input_row[input_column]),
            __bfloat162float(weight_row[input_column]),
            sum);
    }

    return sum;
}

}
