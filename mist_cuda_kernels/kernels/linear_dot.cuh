#ifndef MIST_LINEAR_DOT_CUH
#define MIST_LINEAR_DOT_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "nvfp4.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t projection_tile_chunk_input_columns = MIST_PROJECTION_TILE_CHUNK_INPUT_COLUMNS;
constexpr std::uint32_t projection_consecutive_input_columns_per_lane = projection_tile_chunk_input_columns / threads_per_warp;

static_assert(projection_tile_chunk_input_columns % threads_per_warp == 0);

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

    for (std::uint32_t first_input_column = (threadIdx.x % threads_per_warp) * projection_consecutive_input_columns_per_lane;
         first_input_column < input_column_count;
         first_input_column += projection_tile_chunk_input_columns) {
#pragma unroll
        for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane; ++lane_column) {
            const std::uint32_t input_column = first_input_column + lane_column;

            if (input_column < input_column_count) {
                lane_sum = __fmaf_rn(
                    widened(input_row[input_column]),
                    widened(weight_row[input_column]),
                    lane_sum);
            }
        }
    }

    return warp_sum(lane_sum);
}

struct Nvfp4WeightRow {
    const std::uint8_t* packed;
    const std::uint8_t* block_scales;
    float global_scale;
};

template <typename Input>
__device__ inline float nvfp4_linear_dot(
    const Input* const input_row,
    const Nvfp4WeightRow weight_row,
    const std::uint32_t input_column_count)
{
    static_assert(nvfp4_elements_per_block % projection_consecutive_input_columns_per_lane == 0);

    float lane_sum = 0.0F;

    for (std::uint32_t first_input_column = (threadIdx.x % threads_per_warp) * projection_consecutive_input_columns_per_lane;
         first_input_column < input_column_count;
         first_input_column += projection_tile_chunk_input_columns) {
        const float block_multiplier = nvfp4_block_multiplier(
            weight_row.block_scales[first_input_column / nvfp4_elements_per_block], weight_row.global_scale);

#pragma unroll
        for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane; ++lane_column) {
            const std::uint32_t input_column = first_input_column + lane_column;

            lane_sum = __fmaf_rn(
                widened(input_row[input_column]),
                nvfp4_weight(
                    nvfp4_nibble(
                        weight_row.packed[input_column / nvfp4_elements_per_packed_byte],
                        input_column % nvfp4_elements_per_packed_byte),
                    block_multiplier),
                lane_sum);
        }
    }

    return warp_sum(lane_sum);
}

}

#endif
