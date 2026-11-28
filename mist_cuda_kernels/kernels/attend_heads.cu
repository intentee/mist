#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "kv_cell.cuh"
#include "reductions.cuh"

namespace {

constexpr unsigned int max_threads_per_block = 1024;

using QueryHeadElements = float[max_threads_per_block];

__device__ float query_key_dot(
    const QueryHeadElements& query,
    const __nv_bfloat16* const key,
    const std::uint32_t head_dimension)
{
    const unsigned int lane = threadIdx.x % mist::threads_per_warp;
    float lane_sum = 0.0F;

    for (std::uint32_t column = lane; column < head_dimension; column += mist::threads_per_warp) {
        lane_sum = __fmaf_rn(query[column], __bfloat162float(key[column]), lane_sum);
    }

    return mist::warp_sum(lane_sum);
}

}

extern "C" __global__ void __launch_bounds__(max_threads_per_block) attend_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::KeyCells<const __nv_bfloat16> key_cells,
    const mist::ValueCells<const __nv_bfloat16> value_cells,
    const std::uint32_t* const page_table,
    const mist::PageTableEntryCount page_table_entry_count,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::TokensPerPage tokens_per_page,
    const mist::CellCount cell_count,
    const mist::KeyValueHeadCount key_value_head_count,
    const mist::AttentionScale scale,
    __nv_bfloat16* const output)
{
    cudaGridDependencySynchronize();

    __shared__ QueryHeadElements query;
    __shared__ float tile_weights[max_threads_per_block];
    __shared__ std::uint64_t tile_cells[max_threads_per_block];
    __shared__ mist::BlockReductionScratch<float> warp_maxima;
    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint32_t query_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const unsigned int lane = threadIdx.x % mist::threads_per_warp;
    const unsigned int warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t key_value_head =
        blockIdx.y / (query_head_count / key_value_head_count.value);
    const std::uint64_t query_element =
        (((static_cast<std::uint64_t>(blockIdx.x) * query_head_count) + blockIdx.y) * head_dimension) +
        threadIdx.x;
    const std::uint32_t last_position = token_positions.elements[blockIdx.x];
    const mist::PageTableOffset page_table_offset {token_page_table_offsets.elements[blockIdx.x]};
    const float score_scale = __double2float_rn(scale.value);
    float running_maximum = 0.0F;
    float weight_sum = 0.0F;
    float accumulated = 0.0F;

    query[threadIdx.x] = __bfloat162float(queries.elements[query_element]);

    __syncthreads();

    for (std::uint64_t first_position = 0; first_position <= last_position; first_position += head_dimension) {
        const auto tile_key_count = static_cast<std::uint32_t>(
            min(static_cast<std::uint64_t>(last_position) - first_position + 1, static_cast<std::uint64_t>(head_dimension)));
        auto score = mist::Maximum::identity<float>();
        const std::uint32_t warp_first_key = warp * mist::threads_per_warp;
        const std::uint32_t warp_key_count =
            warp_first_key < tile_key_count ? min(mist::threads_per_warp, tile_key_count - warp_first_key) : 0;
        std::uint64_t lane_cell = 0;

        if (lane < warp_key_count) {
            lane_cell = mist::kv_cell(
                page_table,
                page_table_entry_count,
                page_table_offset,
                static_cast<std::uint32_t>(first_position + warp_first_key + lane),
                tokens_per_page,
                cell_count);
            tile_cells[warp_first_key + lane] = lane_cell;
        }

#pragma unroll 4
        for (std::uint32_t warp_key = 0; warp_key < warp_key_count; ++warp_key) {
            const std::uint64_t cell = __shfl_sync(mist::full_warp_mask, lane_cell, static_cast<int>(warp_key));
            const float key_score = __fmul_rn(
                query_key_dot(
                    query,
                    key_cells.elements + (((cell * key_value_head_count.value) + key_value_head) * head_dimension),
                    head_dimension),
                score_scale);

            if (lane == warp_key) {
                score = key_score;
            }
        }

        const float tile_maximum = mist::block_maximum(score, warp_maxima);
        const float new_maximum = first_position == 0 ? tile_maximum : fmaxf(running_maximum, tile_maximum);
        const float weight = threadIdx.x < tile_key_count ? expf(__fsub_rn(score, new_maximum)) : 0.0F;

        tile_weights[threadIdx.x] = weight;

        const float tile_weight_sum = mist::block_sum(weight, warp_sums);

        if (first_position == 0) {
            weight_sum = tile_weight_sum;
        } else {
            const float correction = expf(__fsub_rn(running_maximum, new_maximum));

            weight_sum = __fmaf_rn(weight_sum, correction, tile_weight_sum);
            accumulated = __fmul_rn(accumulated, correction);
        }

        running_maximum = new_maximum;

        for (std::uint32_t tile_key = 0; tile_key < tile_key_count; ++tile_key) {
            accumulated = __fmaf_rn(
                tile_weights[tile_key],
                __bfloat162float(
                    value_cells.elements
                        [(((tile_cells[tile_key] * key_value_head_count.value) + key_value_head) * head_dimension) +
                         threadIdx.x]),
                accumulated);
        }

        __syncthreads();
    }

    output[query_element] = __float2bfloat16_rn(__fdiv_rn(accumulated, weight_sum));
}
