#ifndef MIST_ATTEND_HEADS_CUH
#define MIST_ATTEND_HEADS_CUH

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_types.h>

#include "kernel_arguments.cuh"
#include "kv_cache_element.cuh"
#include "kv_cell.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace mist {

constexpr unsigned int attend_heads_max_threads_per_block = 1024;
constexpr unsigned int attention_key_slice_count = MIST_ATTENTION_KEY_SLICE_COUNT;
constexpr std::size_t attention_vector_load_bytes = sizeof(float4);
constexpr unsigned int keys_per_key_group = attention_vector_load_bytes / sizeof(float);

using BlockQueryElements = float[attend_heads_max_threads_per_block];
using BlockQueryKeyScalars = float[attend_heads_max_threads_per_block];
using KeySliceWeightedValueSums = float[attend_heads_max_threads_per_block];
using TileKvCellFirstElementIndices = std::uint64_t[attend_heads_max_threads_per_block];
using WarpPartialScalars = float[attend_heads_max_threads_per_block / threads_per_warp];
template <unsigned int MaxBlockQueryCount>
using BlockQueryScalars = float[MaxBlockQueryCount];
template <unsigned int MaxBlockQueryCount>
using BlockQueryCounts = std::uint32_t[MaxBlockQueryCount];
template <unsigned int MaxBlockQueryCount>
using BlockQueryRows = std::uint64_t[MaxBlockQueryCount];
using KeyGroupScalars = float[keys_per_key_group];
using KeyGroupKvCellIndices = std::uint64_t[keys_per_key_group];

struct alignas(attention_vector_load_bytes) AttendHeadsSharedMemory {
    BlockQueryElements queries;
    BlockQueryKeyScalars tile_scores;
    BlockQueryKeyScalars tile_weights;
    TileKvCellFirstElementIndices tile_kv_cell_first_element_indices;
    KeySliceWeightedValueSums key_slice_weighted_value_sums;
    WarpPartialScalars warp_values;
    BlockQueryScalars<attention_key_slice_count> tile_maxima;
    BlockQueryScalars<attention_key_slice_count> tile_weight_sums;
};

template <unsigned int MaxBlockQueryCount>
struct BlockQueryStates {
    BlockQueryCounts<MaxBlockQueryCount> query_positions;
    BlockQueryRows<MaxBlockQueryCount> query_head_rows;
    BlockQueryScalars<MaxBlockQueryCount> running_maxima;
    BlockQueryScalars<MaxBlockQueryCount> weight_sums;
    BlockQueryScalars<MaxBlockQueryCount> accumulated;
};

template <unsigned int MaxBlockQueryCount>
struct KeyTile {
    std::uint64_t first_position;
    std::uint32_t key_count;
    BlockQueryCounts<MaxBlockQueryCount> query_key_counts;
};

struct KeyCellAddressing {
    const std::uint32_t* page_table;
    PageTableEntryCount page_table_entry_count;
    PageTableOffset page_table_offset;
    TokensPerPage tokens_per_page;
    KvPageCount kv_page_count;
    ElementsPerKvPage elements_per_kv_page;
    CellElementCount cell_element_count;
    std::uint64_t head_first_element;
};

struct KeySliceColumn {
    std::uint32_t first_key;
    std::uint32_t end_key;
    std::uint32_t column;
};

struct QueryHeadOfBlock {
    std::uint32_t query_head_count;
    std::uint32_t query_head;
};

template <unsigned int MaxBlockQueryCount, typename Value>
__device__ Value selected_block_query_scalar(const Value (&values)[MaxBlockQueryCount], const std::uint32_t selected_query)
{
    Value selected {};

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        if (query == selected_query) {
            selected = values[query];
        }
    }

    return selected;
}

template <unsigned int MaxBlockQueryCount, typename Combination>
__device__ void reduce_block_query_keys(
    const float value,
    const HeadColumnCount head_column_count,
    WarpPartialScalars& warp_values,
    BlockQueryScalars<attention_key_slice_count>& reductions,
    const Combination combination)
{
    const unsigned int lane = threadIdx.x % threads_per_warp;
    const unsigned int warp = threadIdx.x / threads_per_warp;
    const std::uint32_t warps_per_query = head_column_count.value / threads_per_warp;
    const float warp_value = warp_reduction(value, combination);

    if (lane == 0) {
        warp_values[warp] = warp_value;
    }

    __syncthreads();

    if (warp < MaxBlockQueryCount) {
        const float query_value = warp_reduction(
            lane < warps_per_query ? warp_values[(warp * warps_per_query) + lane] : Combination::template identity<float>(),
            combination);

        if (lane == 0) {
            reductions[warp] = query_value;
        }
    }

    __syncthreads();
}

__device__ inline AttentionQueryTile validated_query_tile(
    const AttentionQueryTile* const query_tiles,
    const TokenCount token_count)
{
    const AttentionQueryTile tile = query_tiles[blockIdx.x];

    if (tile.token_count == 0 || tile.token_count > attention_key_slice_count || tile.first_token > token_count.value ||
        tile.token_count > token_count.value - tile.first_token) {
        __trap();
    }

    return tile;
}

template <unsigned int MaxBlockQueryCount>
__device__ BlockQueryStates<MaxBlockQueryCount> initial_tile_query_states(
    const AttentionQueryTile tile,
    const TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const TokenPositions<const std::uint32_t> token_positions,
    const QueryHeadOfBlock query_head)
{
    BlockQueryStates<MaxBlockQueryCount> states {};

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        if (query < tile.token_count) {
            if (token_page_table_offsets.elements[tile.first_token + query] !=
                token_page_table_offsets.elements[tile.first_token]) {
                __trap();
            }

            states.query_positions[query] = token_positions.elements[tile.first_token + query];
            states.query_head_rows[query] =
                (static_cast<std::uint64_t>(tile.first_token + query) * query_head.query_head_count) + query_head.query_head;
        }
    }

    return states;
}

template <unsigned int MaxBlockQueryCount>
__device__ void stage_block_queries(
    BlockQueryElements& staged_queries,
    const Queries<const __nv_bfloat16> queries,
    const std::uint32_t query_count,
    const BlockQueryStates<MaxBlockQueryCount>& states,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t thread_query = threadIdx.x / head_column_count.value;

    if (thread_query < query_count) {
        staged_queries[threadIdx.x] = __bfloat162float(
            queries.elements[(selected_block_query_scalar(states.query_head_rows, thread_query) * head_column_count.value) + (threadIdx.x % head_column_count.value)]);
    }
}

template <unsigned int MaxBlockQueryCount>
__device__ KeyTile<MaxBlockQueryCount> key_tile_of(
    const BlockQueryStates<MaxBlockQueryCount>& states,
    const std::uint32_t query_count,
    const std::uint64_t first_position,
    const HeadColumnCount head_column_count)
{
    KeyTile<MaxBlockQueryCount> key_tile {first_position, 0, {}};

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        if (query < query_count && states.query_positions[query] >= first_position) {
            key_tile.query_key_counts[query] = static_cast<std::uint32_t>(min(
                static_cast<std::uint64_t>(states.query_positions[query]) - first_position + 1,
                static_cast<std::uint64_t>(head_column_count.value)));
        }

        key_tile.key_count = max(key_tile.key_count, key_tile.query_key_counts[query]);
    }

    return key_tile;
}

template <unsigned int MaxBlockQueryCount>
__device__ void stage_key_cell_indices(
    TileKvCellFirstElementIndices& indices,
    const KeyCellAddressing addressing,
    const KeyTile<MaxBlockQueryCount>& key_tile)
{
    if (threadIdx.x < key_tile.key_count) {
        indices[threadIdx.x] = kv_cell_first_element(
                                   addressing.page_table,
                                   addressing.page_table_entry_count,
                                   addressing.page_table_offset,
                                   static_cast<std::uint32_t>(key_tile.first_position + threadIdx.x),
                                   addressing.tokens_per_page,
                                   addressing.kv_page_count,
                                   addressing.elements_per_kv_page,
                                   addressing.cell_element_count) +
                               addressing.head_first_element;
    }
}

template <unsigned int MaxBlockQueryCount, typename CacheElement>
__device__ void accumulate_lane_query_key_products(
    BlockQueryScalars<MaxBlockQueryCount>& lane_sums,
    const BlockQueryElements& staged_queries,
    const CacheElement* const key,
    const std::uint32_t tile_key,
    const KeyTile<MaxBlockQueryCount>& key_tile,
    const HeadColumnCount head_column_count)
{
    for (std::uint32_t column = threadIdx.x % threads_per_warp; column < head_column_count.value; column += threads_per_warp) {
        const float key_element = widened(key[column]);

#pragma unroll
        for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
            if (tile_key < key_tile.query_key_counts[query]) {
                lane_sums[query] =
                    __fmaf_rn(staged_queries[(query * head_column_count.value) + column], key_element, lane_sums[query]);
            }
        }
    }
}

template <unsigned int MaxBlockQueryCount, typename CacheElement>
__device__ void score_tile_keys(
    AttendHeadsSharedMemory& shared_memory,
    const CacheElement* const key_cells,
    const KeyTile<MaxBlockQueryCount>& key_tile,
    const HeadColumnCount head_column_count,
    const float score_scale)
{
    const std::uint32_t warp_count = blockDim.x / threads_per_warp;
    const std::uint32_t keys_per_warp = (head_column_count.value + warp_count - 1) / warp_count;
    const std::uint32_t warp_first_key = (threadIdx.x / threads_per_warp) * keys_per_warp;
    const std::uint32_t warp_end_key = min(warp_first_key + keys_per_warp, key_tile.key_count);

    for (std::uint32_t tile_key = warp_first_key; tile_key < warp_end_key; ++tile_key) {
        BlockQueryScalars<MaxBlockQueryCount> lane_sums {};

        accumulate_lane_query_key_products(
            lane_sums,
            shared_memory.queries,
            key_cells + shared_memory.tile_kv_cell_first_element_indices[tile_key],
            tile_key,
            key_tile,
            head_column_count);

#pragma unroll
        for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
            if (tile_key < key_tile.query_key_counts[query]) {
                const float key_score = __fmul_rn(warp_sum(lane_sums[query]), score_scale);

                if (threadIdx.x % threads_per_warp == 0) {
                    shared_memory.tile_scores[(query * head_column_count.value) + tile_key] = key_score;
                }
            }
        }
    }
}

template <unsigned int MaxBlockQueryCount>
__device__ void advance_block_query_states(
    BlockQueryStates<MaxBlockQueryCount>& states,
    const BlockQueryScalars<MaxBlockQueryCount>& new_maxima,
    const AttendHeadsSharedMemory& shared_memory,
    const KeyTile<MaxBlockQueryCount>& key_tile)
{
#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        if (key_tile.query_key_counts[query] > 0) {
            if (key_tile.first_position == 0) {
                states.weight_sums[query] = shared_memory.tile_weight_sums[query];
            } else {
                const float correction = expf(__fsub_rn(states.running_maxima[query], new_maxima[query]));

                states.weight_sums[query] = __fmaf_rn(states.weight_sums[query], correction, shared_memory.tile_weight_sums[query]);
                states.accumulated[query] = __fmul_rn(states.accumulated[query], correction);
            }

            states.running_maxima[query] = new_maxima[query];
        }
    }
}

template <unsigned int MaxBlockQueryCount>
__device__ void weigh_tile_keys(
    AttendHeadsSharedMemory& shared_memory,
    BlockQueryStates<MaxBlockQueryCount>& states,
    const KeyTile<MaxBlockQueryCount>& key_tile,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t thread_query = threadIdx.x / head_column_count.value;
    const std::uint32_t thread_key = threadIdx.x % head_column_count.value;
    const std::uint32_t thread_key_count = selected_block_query_scalar(key_tile.query_key_counts, thread_query);
    const float score = thread_key < thread_key_count ? shared_memory.tile_scores[threadIdx.x] : Maximum::identity<float>();

    reduce_block_query_keys<MaxBlockQueryCount>(score, head_column_count, shared_memory.warp_values, shared_memory.tile_maxima, Maximum {});

    BlockQueryScalars<MaxBlockQueryCount> new_maxima;

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        new_maxima[query] = key_tile.first_position == 0
            ? shared_memory.tile_maxima[query]
            : fmaxf(states.running_maxima[query], shared_memory.tile_maxima[query]);
    }

    const float weight = thread_key < thread_key_count
        ? expf(__fsub_rn(score, selected_block_query_scalar(new_maxima, thread_query)))
        : 0.0F;

    shared_memory.tile_weights[threadIdx.x] = weight;

    reduce_block_query_keys<MaxBlockQueryCount>(weight, head_column_count, shared_memory.warp_values, shared_memory.tile_weight_sums, Sum {});
    advance_block_query_states(states, new_maxima, shared_memory, key_tile);
}

template <typename CacheElement>
__device__ void load_key_group_values(
    KeyGroupScalars& values,
    const TileKvCellFirstElementIndices& indices,
    const CacheElement* const value_cells,
    const KeySliceColumn slice_column,
    const std::uint32_t group_first_key)
{
    KeyGroupKvCellIndices group_indices;

    std::memcpy(
        &group_indices,
        __builtin_assume_aligned(&indices[group_first_key], attention_vector_load_bytes),
        sizeof(group_indices));

#pragma unroll
    for (unsigned int group_key = 0; group_key < keys_per_key_group; ++group_key) {
        values[group_key] = group_first_key + group_key < slice_column.end_key
            ? widened(value_cells[group_indices[group_key] + slice_column.column])
            : 0.0F;
    }
}

template <unsigned int MaxBlockQueryCount>
__device__ void accumulate_key_group_values(
    BlockQueryScalars<MaxBlockQueryCount>& accumulated,
    const KeyGroupScalars& values,
    const BlockQueryKeyScalars& tile_weights,
    const KeyTile<MaxBlockQueryCount>& key_tile,
    const KeySliceColumn slice_column,
    const std::uint32_t group_first_key,
    const HeadColumnCount head_column_count)
{

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        KeyGroupScalars weights;

        std::memcpy(
            &weights,
            __builtin_assume_aligned(&tile_weights[(query * head_column_count.value) + group_first_key], attention_vector_load_bytes),
            sizeof(weights));

#pragma unroll
        for (unsigned int group_key = 0; group_key < keys_per_key_group; ++group_key) {
            const std::uint32_t tile_key = group_first_key + group_key;

            if (tile_key < slice_column.end_key && tile_key < key_tile.query_key_counts[query]) {
                accumulated[query] = __fmaf_rn(weights[group_key], values[group_key], accumulated[query]);
            }
        }
    }
}

template <unsigned int MaxBlockQueryCount, typename CacheElement>
__device__ void accumulate_tile_values(
    BlockQueryScalars<MaxBlockQueryCount>& accumulated,
    const AttendHeadsSharedMemory& shared_memory,
    const CacheElement* const value_cells,
    const KeyTile<MaxBlockQueryCount>& key_tile,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t keys_per_key_slice = (head_column_count.value + attention_key_slice_count - 1) / attention_key_slice_count;
    const std::uint32_t first_key = (threadIdx.x / head_column_count.value) * keys_per_key_slice;
    const KeySliceColumn slice_column {
        first_key,
        min(first_key + keys_per_key_slice, key_tile.key_count),
        threadIdx.x % head_column_count.value,
    };

    for (std::uint32_t group_first_key = slice_column.first_key; group_first_key < slice_column.end_key;
         group_first_key += keys_per_key_group) {
        KeyGroupScalars values;

        load_key_group_values(
            values, shared_memory.tile_kv_cell_first_element_indices, value_cells, slice_column, group_first_key);
        accumulate_key_group_values(
            accumulated, values, shared_memory.tile_weights, key_tile, slice_column, group_first_key, head_column_count);
    }
}

template <unsigned int MaxBlockQueryCount, typename KvCache>
__device__ void store_tile_outputs(
    KeySliceWeightedValueSums& key_slice_sums,
    const BlockQueryStates<MaxBlockQueryCount>& states,
    const std::uint32_t query_count,
    const KvCache cache,
    __nv_bfloat16* const outputs,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t column = threadIdx.x % head_column_count.value;

#pragma unroll
    for (unsigned int query = 0; query < MaxBlockQueryCount; ++query) {
        if (query < query_count) {
            key_slice_sums[threadIdx.x] = states.accumulated[query];

            __syncthreads();

            if (threadIdx.x < head_column_count.value) {
                float head_sum = key_slice_sums[column];

                for (std::uint32_t later_key_slice = 1; later_key_slice < attention_key_slice_count; ++later_key_slice) {
                    head_sum = __fadd_rn(head_sum, key_slice_sums[(later_key_slice * head_column_count.value) + column]);
                }

                outputs[(states.query_head_rows[query] * head_column_count.value) + column] =
                    __float2bfloat16_rn(scaled_by_value_scale(cache, __fdiv_rn(head_sum, states.weight_sums[query])));
            }

            __syncthreads();
        }
    }
}

template <typename KvCache>
struct AttendedKeysAndValues {
    KeyCells<const typename KvCache::Element> key_cells;
    ValueCells<const typename KvCache::Element> value_cells;
    KvCache cache;
    KeyCellAddressing addressing;
};

struct TileQueriesAndOutputs {
    Queries<const __nv_bfloat16> queries;
    __nv_bfloat16* outputs;
};

template <unsigned int MaxBlockQueryCount>
struct BlockQueries {
    std::uint32_t count;
    BlockQueryStates<MaxBlockQueryCount> states;
};

enum class AttentionBlockQueryAssignment : std::uint8_t {
    QueryHeadOfOneTile,
    QueryHeadGroupPassOfOneToken,
};

struct QueryHeadGroupPass {
    std::uint32_t first_query_head;
    std::uint32_t query_head_count;
};

template <unsigned int MaxBlockQueryCount, typename KvCache>
__device__ void attend_block_queries(
    AttendHeadsSharedMemory& shared_memory,
    BlockQueries<MaxBlockQueryCount> block_queries,
    const AttendedKeysAndValues<KvCache> keys_and_values,
    const TileQueriesAndOutputs queries_and_outputs,
    const HeadColumnCount head_column_count,
    const float score_scale)
{
    BlockQueryStates<MaxBlockQueryCount>& states = block_queries.states;
    std::uint32_t last_position = 0;

#pragma unroll
    for (const std::uint32_t query_position : states.query_positions) {
        last_position = max(last_position, query_position);
    }

    stage_block_queries(shared_memory.queries, queries_and_outputs.queries, block_queries.count, states, head_column_count);

    for (std::uint64_t first_position = 0; first_position <= last_position; first_position += head_column_count.value) {
        const KeyTile<MaxBlockQueryCount> key_tile = key_tile_of(states, block_queries.count, first_position, head_column_count);

        stage_key_cell_indices(shared_memory.tile_kv_cell_first_element_indices, keys_and_values.addressing, key_tile);
        __syncthreads();
        score_tile_keys(shared_memory, keys_and_values.key_cells.elements, key_tile, head_column_count, score_scale);
        __syncthreads();
        weigh_tile_keys(shared_memory, states, key_tile, head_column_count);
        accumulate_tile_values(
            states.accumulated, shared_memory, keys_and_values.value_cells.elements, key_tile, head_column_count);
        __syncthreads();
    }

    store_tile_outputs(
        shared_memory.key_slice_weighted_value_sums,
        states,
        block_queries.count,
        keys_and_values.cache,
        queries_and_outputs.outputs,
        head_column_count);
}

__device__ inline BlockQueries<attention_key_slice_count> head_group_pass_queries(
    const AttentionQueryTile tile,
    const TokenPositions<const std::uint32_t> token_positions,
    const QueryHeadCount query_heads_per_token,
    const QueryHeadGroupPass pass)
{
    if (tile.token_count != 1) {
        __trap();
    }

    BlockQueries<attention_key_slice_count> block_queries {pass.query_head_count, {}};

#pragma unroll
    for (unsigned int query = 0; query < attention_key_slice_count; ++query) {
        if (query < pass.query_head_count) {
            block_queries.states.query_positions[query] = token_positions.elements[tile.first_token];
            block_queries.states.query_head_rows[query] =
                (static_cast<std::uint64_t>(tile.first_token) * query_heads_per_token.value) + pass.first_query_head + query;
        }
    }

    return block_queries;
}

template <AttentionBlockQueryAssignment QueryAssignment, typename KvCache>
__device__ void attend_heads_of(
    AttendHeadsSharedMemory& shared_memory,
    const Queries<const __nv_bfloat16> queries,
    const KeyCells<const typename KvCache::Element> key_cells,
    const ValueCells<const typename KvCache::Element> value_cells,
    const KvCache cache,
    const std::uint32_t* const page_table,
    const PageTableEntryCount page_table_entry_count,
    const TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const TokenPositions<const std::uint32_t> token_positions,
    const AttentionQueryTile* const query_tiles,
    const TokenCount token_count,
    const TokensPerPage tokens_per_page,
    const KvPageCount kv_page_count,
    const ElementsPerKvPage elements_per_kv_page,
    const QueryHeadCount query_head_count,
    const KeyValueHeadCount key_value_head_count,
    const HeadColumnCount head_column_count,
    const AttentionScale scale,
    __nv_bfloat16* const output)
{
    const AttentionQueryTile tile = validated_query_tile(query_tiles, token_count);
    const std::uint32_t query_heads_per_key_value_head = query_head_count.value / key_value_head_count.value;
    const std::uint32_t passes_per_query_head_group =
        (query_heads_per_key_value_head + attention_key_slice_count - 1) / attention_key_slice_count;
    const std::uint32_t key_value_head = QueryAssignment == AttentionBlockQueryAssignment::QueryHeadGroupPassOfOneToken
        ? blockIdx.y / passes_per_query_head_group
        : blockIdx.y / query_heads_per_key_value_head;
    const KeyCellAddressing addressing {
        page_table,
        page_table_entry_count,
        PageTableOffset {token_page_table_offsets.elements[tile.first_token]},
        tokens_per_page,
        kv_page_count,
        elements_per_kv_page,
        CellElementCount {key_value_head_count.value * head_column_count.value},
        static_cast<std::uint64_t>(key_value_head) * head_column_count.value,
    };
    const AttendedKeysAndValues<KvCache> keys_and_values {key_cells, value_cells, cache, addressing};
    const TileQueriesAndOutputs queries_and_outputs {queries, output};
    const float score_scale = attention_score_scale(cache, scale.value);

    if constexpr (QueryAssignment == AttentionBlockQueryAssignment::QueryHeadGroupPassOfOneToken) {
        const std::uint32_t first_query_head_of_pass_in_group = (blockIdx.y % passes_per_query_head_group) * attention_key_slice_count;
        const QueryHeadGroupPass pass {
            (key_value_head * query_heads_per_key_value_head) + first_query_head_of_pass_in_group,
            min(attention_key_slice_count, query_heads_per_key_value_head - first_query_head_of_pass_in_group),
        };

        attend_block_queries<attention_key_slice_count>(
            shared_memory,
            head_group_pass_queries(tile, token_positions, query_head_count, pass),
            keys_and_values,
            queries_and_outputs,
            head_column_count,
            score_scale);
    } else {
        const QueryHeadOfBlock query_head {query_head_count.value, blockIdx.y};

        if (tile.token_count == 1) {
            attend_block_queries<1>(
                shared_memory,
                BlockQueries<1> {1, initial_tile_query_states<1>(tile, token_page_table_offsets, token_positions, query_head)},
                keys_and_values,
                queries_and_outputs,
                head_column_count,
                score_scale);
        } else {
            attend_block_queries<attention_key_slice_count>(
                shared_memory,
                BlockQueries<attention_key_slice_count> {
                    tile.token_count,
                    initial_tile_query_states<attention_key_slice_count>(tile, token_page_table_offsets, token_positions, query_head)},
                keys_and_values,
                queries_and_outputs,
                head_column_count,
                score_scale);
        }
    }
}

}

#endif
