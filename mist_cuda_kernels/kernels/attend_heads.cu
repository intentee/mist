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
using TileKeyScalars = float[max_threads_per_block];
using KeySliceValueSums = float[max_threads_per_block];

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
    const mist::KvPageCount kv_page_count,
    const mist::ElementsPerKvPage elements_per_kv_page,
    const mist::KeyValueHeadCount key_value_head_count,
    const mist::HeadColumnCount head_column_count,
    const mist::AttentionScale scale,
    __nv_bfloat16* const output)
{
    cudaGridDependencySynchronize();

    __shared__ QueryHeadElements query;
    __shared__ TileKeyScalars tile_scores;
    __shared__ TileKeyScalars tile_weights;
    __shared__ std::uint64_t tile_key_head_first_elements[max_threads_per_block];
    __shared__ KeySliceValueSums key_slice_value_sums;
    __shared__ mist::BlockReductionScratch<float> warp_maxima;
    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint32_t query_head_count = gridDim.y;
    const std::uint32_t head_dimension = head_column_count.value;
    const std::uint32_t key_slice_count = blockDim.x / head_dimension;
    const std::uint32_t key_slice = threadIdx.x / head_dimension;
    const std::uint32_t column = threadIdx.x % head_dimension;
    const std::uint32_t warp_count = blockDim.x / mist::threads_per_warp;
    const std::uint32_t keys_per_warp = (head_dimension + warp_count - 1) / warp_count;
    const std::uint32_t keys_per_key_slice = (head_dimension + key_slice_count - 1) / key_slice_count;
    const unsigned int lane = threadIdx.x % mist::threads_per_warp;
    const unsigned int warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t key_value_head =
        blockIdx.y / (query_head_count / key_value_head_count.value);
    const std::uint64_t query_head_offset =
        ((static_cast<std::uint64_t>(blockIdx.x) * query_head_count) + blockIdx.y) * head_dimension;
    const std::uint32_t last_position = token_positions.elements[blockIdx.x];
    const mist::PageTableOffset page_table_offset {token_page_table_offsets.elements[blockIdx.x]};
    const float score_scale = __double2float_rn(scale.value);
    float running_maximum = 0.0F;
    float weight_sum = 0.0F;
    float accumulated = 0.0F;

    if (threadIdx.x < head_dimension) {
        query[threadIdx.x] = __bfloat162float(queries.elements[query_head_offset + threadIdx.x]);
    }

    for (std::uint64_t first_position = 0; first_position <= last_position; first_position += head_dimension) {
        const auto tile_key_count = static_cast<std::uint32_t>(
            min(static_cast<std::uint64_t>(last_position) - first_position + 1, static_cast<std::uint64_t>(head_dimension)));

        if (threadIdx.x < tile_key_count) {
            tile_key_head_first_elements[threadIdx.x] = mist::kv_cell_first_element(
                page_table,
                page_table_entry_count,
                page_table_offset,
                static_cast<std::uint32_t>(first_position + threadIdx.x),
                tokens_per_page,
                kv_page_count,
                elements_per_kv_page,
                mist::CellElementCount {key_value_head_count.value * head_dimension}) +
                (static_cast<std::uint64_t>(key_value_head) * head_dimension);
        }

        __syncthreads();

        const std::uint32_t warp_first_key = warp * keys_per_warp;
        const std::uint32_t warp_end_key = min(warp_first_key + keys_per_warp, tile_key_count);

        for (std::uint32_t tile_key = warp_first_key; tile_key < warp_end_key; ++tile_key) {
            const float key_score = __fmul_rn(
                query_key_dot(
                    query,
                    key_cells.elements + tile_key_head_first_elements[tile_key],
                    head_dimension),
                score_scale);

            if (lane == 0) {
                tile_scores[tile_key] = key_score;
            }
        }

        __syncthreads();

        const float score = threadIdx.x < tile_key_count ? tile_scores[threadIdx.x] : mist::Maximum::identity<float>();
        const float tile_maximum = mist::block_maximum(score, warp_maxima);
        const float new_maximum = first_position == 0 ? tile_maximum : fmaxf(running_maximum, tile_maximum);
        const float weight = threadIdx.x < tile_key_count ? expf(__fsub_rn(score, new_maximum)) : 0.0F;

        if (threadIdx.x < head_dimension) {
            tile_weights[threadIdx.x] = weight;
        }

        const float tile_weight_sum = mist::block_sum(weight, warp_sums);

        if (first_position == 0) {
            weight_sum = tile_weight_sum;
        } else {
            const float correction = expf(__fsub_rn(running_maximum, new_maximum));

            weight_sum = __fmaf_rn(weight_sum, correction, tile_weight_sum);
            accumulated = __fmul_rn(accumulated, correction);
        }

        running_maximum = new_maximum;

        const std::uint32_t group_first_key = key_slice * keys_per_key_slice;
        const std::uint32_t group_end_key = min(group_first_key + keys_per_key_slice, tile_key_count);

        for (std::uint32_t tile_key = group_first_key; tile_key < group_end_key; ++tile_key) {
            accumulated = __fmaf_rn(
                tile_weights[tile_key],
                __bfloat162float(
                    value_cells.elements[tile_key_head_first_elements[tile_key] + column]),
                accumulated);
        }

        __syncthreads();
    }

    key_slice_value_sums[threadIdx.x] = accumulated;

    __syncthreads();

    if (key_slice == 0) {
        float head_sum = key_slice_value_sums[column];

        for (std::uint32_t later_key_slice = 1; later_key_slice < key_slice_count; ++later_key_slice) {
            head_sum = __fadd_rn(head_sum, key_slice_value_sums[(later_key_slice * head_dimension) + column]);
        }

        output[query_head_offset + column] = __float2bfloat16_rn(__fdiv_rn(head_sum, weight_sum));
    }
}
