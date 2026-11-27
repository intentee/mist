#ifndef MIST_LINEAR_DOT_CUH
#define MIST_LINEAR_DOT_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "reductions.cuh"

namespace mist {

__device__ inline float widened(const __nv_bfloat16 value)
{
    return __bfloat162float(value);
}

__device__ inline float widened(const float value)
{
    return value;
}

__device__ inline std::uint32_t warp_output_column()
{
    return (blockIdx.y * (blockDim.x / threads_per_warp)) + (threadIdx.x / threads_per_warp);
}

__device__ inline bool first_lane_of_warp()
{
    return threadIdx.x % threads_per_warp == 0;
}

template <typename Input, typename Weight>
__device__ inline float linear_dot(
    const Input* const input_row,
    const Weight* const weight_row,
    const std::uint32_t input_column_count)
{
    float lane_sum = 0.0F;

    for (std::uint32_t input_column = threadIdx.x % threads_per_warp;
         input_column < input_column_count;
         input_column += threads_per_warp) {
        lane_sum = __fmaf_rn(
            widened(input_row[input_column]),
            widened(weight_row[input_column]),
            lane_sum);
    }

    return warp_sum(lane_sum);
}

}

#endif
