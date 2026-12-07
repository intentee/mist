#ifndef MIST_GATED_DELTA_RULE_HEADS_CUH
#define MIST_GATED_DELTA_RULE_HEADS_CUH

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_pipeline_primitives.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_tensor_core_chunk.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "mid_segment_snapshot_saves.cuh"

namespace mist::gated_delta_rule_heads {

namespace tensor_cores = mist::delta_rule_tensor_cores;

constexpr std::uint32_t chunk_rows = tensor_cores::chunk_rows;
constexpr std::uint32_t tile_columns = tensor_cores::tile_columns;
constexpr std::uint32_t warps_per_tile = tensor_cores::warps_per_tile;
constexpr std::uint32_t threads_per_block = warps_per_tile * mist::threads_per_warp;
constexpr std::uint32_t bf16_per_vector = tensor_cores::bf16_per_vector;
constexpr std::uint32_t bf16_per_half_vector = MIST_DELTA_RULE_BF16_PER_STAGED_COPY;

static_assert(bf16_per_half_vector == sizeof(uint2) / sizeof(__nv_bfloat16));
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);
/// Four floats past each staged row of open-chunk residuals, so the rows 2t and 2t + 1 that the four threads of a lane group read start
/// 8t banks apart (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory": 32 banks of 4 bytes).
constexpr std::uint32_t staged_residual_row_floats = tile_columns + 4;

using tensor_cores::Accumulator;
using tensor_cores::RowFragments;
using tensor_cores::ChunkProjections;
using tensor_cores::StagedKeyRow;
using tensor_cores::StagedWeightRow;

struct StagedChunk {
    __align__(16) StagedKeyRow keys[chunk_rows];
    __align__(16) StagedKeyRow queries[chunk_rows];
    __align__(16) __nv_bfloat16 values[chunk_rows][tile_columns];
    __align__(16) StagedWeightRow residual_weights[chunk_rows];
    __align__(16) StagedWeightRow query_weights[chunk_rows];
    float decays_since_chunk_start[chunk_rows];
    __align__(16) mist::DeltaRuleTokenGate gates[chunk_rows];
    __align__(16) float open_chunk_residuals[chunk_rows][staged_residual_row_floats];
    float decays_to_chunk_end[chunk_rows];
};

template <std::uint32_t StagedChunks>
struct ChunkStaging {
    StagedChunk chunks[StagedChunks];
    ChunkProjections warp_projections[warps_per_tile][mist::threads_per_warp];
};

struct HeadTokenRows {
    const __nv_bfloat16* queries;
    const __nv_bfloat16* keys;
    std::uint32_t query_key_head;
    std::uint32_t query_key_head_count;
    std::uint32_t key_dimension;
};

struct HeadValueColumns {
    const __nv_bfloat16* values;
    std::uint64_t row_column_count;
    std::uint64_t first_column;
};

struct HeadChunkInputs {
    HeadTokenRows token_rows;
    HeadValueColumns value_columns;
    const mist::DeltaRuleTokenGate* token_gates;
    mist::DeltaRuleChunkCoefficientInputs coefficients;
    std::uint32_t value_head;
    std::uint32_t value_head_count;
};

struct HeadCache {
    float* state;
    mist::DeltaRuleOpenChunkRows open_chunk;
    const __nv_bfloat16* open_chunk_keys;
    std::uint32_t value_dimension;
};

struct TileColumns {
    std::uint32_t first_column;
    std::uint32_t column_count;
};

__device__ inline std::uint32_t bf16_elements_per_copy(const bool vector_aligned)
{
    return vector_aligned ? bf16_per_vector : bf16_per_half_vector;
}

__device__ inline void copy_bf16_elements(void* const destination, const void* const source, const std::uint32_t element_count)
{
    __pipeline_memcpy_async(destination, source, element_count * sizeof(__nv_bfloat16));
}

/// Zeroes the staged key and query columns past a key dimension below the staged maximum once: the state holds zeros there, and an
/// unwritten column could hold a NaN that a zero does not cancel. A row a chunk does not stage feeds only output columns no store reads.
template <std::uint32_t StagedChunks>
__device__ inline void zero_padded_key_columns(ChunkStaging<StagedChunks>& staging, const std::uint32_t key_dimension)
{
    const std::uint32_t padded_columns = tensor_cores::max_key_dimension - key_dimension;

    for (StagedChunk& staged : staging.chunks) {
        for (std::uint32_t element = threadIdx.x; element < chunk_rows * padded_columns; element += blockDim.x) {
            const std::uint32_t row = element / padded_columns;
            const std::uint32_t column = key_dimension + (element % padded_columns);

            staged.keys[row][column] = __float2bfloat16_rn(0.0F);
            staged.queries[row][column] = __float2bfloat16_rn(0.0F);
        }
    }
}

/// Stages the keys and queries of the new rows and, when the chunk completes and advances the state, the open chunk's keys.
__device__ inline void stage_key_and_query_rows(
    StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadCache& cache,
    const mist::DeltaRuleChunk chunk)
{
    const HeadTokenRows rows = inputs.token_rows;
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(rows.key_dimension % bf16_per_vector == 0);
    const std::uint32_t copies_per_row = rows.key_dimension / elements_per_copy;
    const std::uint32_t first_staged_row = mist::delta_rule_chunk_completes(chunk) ? 0 : chunk.first_new_row;
    const std::uint32_t staged_row_count = chunk.row_end - first_staged_row;

    for (std::uint32_t copy = threadIdx.x; copy < staged_row_count * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = first_staged_row + (copy / copies_per_row);
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;

        if (row < chunk.first_new_row) {
            copy_bf16_elements(
                &staged.keys[row][first_column],
                &cache.open_chunk_keys[(static_cast<std::uint64_t>(row) * rows.key_dimension) + first_column],
                elements_per_copy);
        } else {
            const std::uint64_t token_element =
                ((((static_cast<std::uint64_t>(chunk.first_new_token) + row - chunk.first_new_row) * rows.query_key_head_count) +
                  rows.query_key_head) *
                 rows.key_dimension) +
                first_column;

            copy_bf16_elements(&staged.keys[row][first_column], &rows.keys[token_element], elements_per_copy);
            copy_bf16_elements(&staged.queries[row][first_column], &rows.queries[token_element], elements_per_copy);
        }
    }
}

__device__ inline void stage_value_columns(StagedChunk& staged, const HeadChunkInputs& inputs, const mist::DeltaRuleChunk chunk, const TileColumns tile)
{
    const HeadValueColumns columns = inputs.value_columns;
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(
        columns.row_column_count % bf16_per_vector == 0 && columns.first_column % bf16_per_vector == 0 &&
        tile.column_count % bf16_per_vector == 0);
    const std::uint32_t copies_per_row = tile.column_count / elements_per_copy;
    const std::uint32_t new_row_count = chunk.row_end - chunk.first_new_row;

    for (std::uint32_t copy = threadIdx.x; copy < new_row_count * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = chunk.first_new_row + (copy / copies_per_row);
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;
        const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

        copy_bf16_elements(
            &staged.values[row][first_column],
            &columns.values[(token * columns.row_column_count) + columns.first_column + tile.first_column + first_column],
            elements_per_copy);
    }
}

/// Stages the residual weights of every row up to the last new one, the query weights, decays and gates of the new rows and, when the
/// chunk completes, the decays from each row to its end.
__device__ inline void stage_chunk_weights(StagedChunk& staged, const HeadChunkInputs& inputs, const HeadCache& cache, const mist::DeltaRuleChunk chunk)
{
    constexpr std::uint32_t vectors_per_row = chunk_rows / floats_per_vector;
    const std::uint64_t first_new_row_token_value_head =
        (static_cast<std::uint64_t>(chunk.first_new_token) * inputs.value_head_count) + inputs.value_head;
    const auto token_value_head_of = [&](const std::uint32_t row) {
        return first_new_row_token_value_head + (static_cast<std::uint64_t>(row - chunk.first_new_row) * inputs.value_head_count);
    };

    for (std::uint32_t vector = threadIdx.x; vector < chunk.row_end * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::uint32_t first_weight = (vector % vectors_per_row) * floats_per_vector;

        if (row < chunk.first_new_row) {
            __pipeline_memcpy_async(
                &staged.residual_weights[row][first_weight],
                &cache.open_chunk.residual_weights[(static_cast<std::uint64_t>(row) * chunk_rows) + first_weight],
                sizeof(float4));
        } else {
            const std::uint64_t first_coefficient = (token_value_head_of(row) * chunk_rows) + first_weight;

            __pipeline_memcpy_async(
                &staged.residual_weights[row][first_weight], &inputs.coefficients.residual_weights[first_coefficient], sizeof(float4));
            __pipeline_memcpy_async(
                &staged.query_weights[row][first_weight], &inputs.coefficients.query_coefficients[first_coefficient], sizeof(float4));

            if (row == chunk_rows - 1) {
                __pipeline_memcpy_async(
                    &staged.decays_to_chunk_end[first_weight], &inputs.coefficients.decays_to_chunk_end[first_coefficient], sizeof(float4));
            }
        }
    }

    for (std::uint32_t row = chunk.first_new_row + threadIdx.x; row < chunk.row_end; row += blockDim.x) {
        __pipeline_memcpy_async(
            &staged.decays_since_chunk_start[row], &inputs.coefficients.decays_since_chunk_start[token_value_head_of(row)], sizeof(float));
        __pipeline_memcpy_async(&staged.gates[row], &inputs.token_gates[token_value_head_of(row)], sizeof(mist::DeltaRuleTokenGate));
    }
}

/// Stages the open chunk's residuals of the tile's columns, the rows before the first new one.
__device__ inline void stage_open_chunk_residuals(StagedChunk& staged, const HeadCache& cache, const mist::DeltaRuleChunk chunk, const TileColumns tile)
{
    const std::uint32_t vectors_per_row = tile.column_count / floats_per_vector;

    for (std::uint32_t vector = threadIdx.x; vector < chunk.first_new_row * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::uint32_t first_column = (vector % vectors_per_row) * floats_per_vector;

        __pipeline_memcpy_async(
            &staged.open_chunk_residuals[row][first_column],
            &cache.open_chunk.residuals[(static_cast<std::uint64_t>(row) * cache.value_dimension) + tile.first_column + first_column],
            sizeof(float4));
    }
}

__device__ __forceinline__ void stage_chunk(StagedChunk& staged, const HeadChunkInputs& inputs, const HeadCache& cache, const mist::DeltaRuleChunk chunk, const TileColumns tile)
{
    stage_open_chunk_residuals(staged, cache, chunk, tile);
    stage_key_and_query_rows(staged, inputs, cache, chunk);
    stage_value_columns(staged, inputs, chunk, tile);
    stage_chunk_weights(staged, inputs, cache, chunk);
}

__device__ inline std::uint32_t first_warp_key()
{
    return (threadIdx.x / mist::threads_per_warp) * tensor_cores::keys_per_warp;
}

__device__ inline bool state_cell_pair_exists(const std::uint32_t key, const std::uint32_t column, const std::uint32_t key_dimension, const TileColumns tile)
{
    return key < key_dimension && column < tile.column_count;
}

__device__ inline std::uint64_t state_cell(const std::uint32_t key, const std::uint32_t column, const std::uint32_t key_dimension, const TileColumns tile)
{
    return (static_cast<std::uint64_t>(tile.first_column + column) * key_dimension) + key;
}

__device__ inline void load_warp_state(const float* const head_state, const std::uint32_t key_dimension, const TileColumns tile, Accumulator (&state)[tensor_cores::key_fragments_per_warp])
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
        const std::uint32_t key = first_warp_key() + (fragment * tensor_cores::fragment_columns) + (2 * lane.thread_in_group);

#pragma unroll
        for (std::uint32_t column_half = 0; column_half < 2; ++column_half) {
            const std::uint32_t column = lane.group + (tensor_cores::fragment_columns * column_half);
            float2 cells = make_float2(0.0F, 0.0F);

            if (state_cell_pair_exists(key, column, key_dimension, tile)) {
                std::memcpy(&cells, __builtin_assume_aligned(&head_state[state_cell(key, column, key_dimension, tile)], sizeof(float2)), sizeof(cells));
            }

            state[fragment][2 * column_half] = cells.x;
            state[fragment][(2 * column_half) + 1] = cells.y;
        }
    }
}

__device__ inline void store_warp_state(const Accumulator (&state)[tensor_cores::key_fragments_per_warp], const std::uint32_t key_dimension, const TileColumns tile, float* const head_state)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
        const std::uint32_t key = first_warp_key() + (fragment * tensor_cores::fragment_columns) + (2 * lane.thread_in_group);

#pragma unroll
        for (std::uint32_t column_half = 0; column_half < 2; ++column_half) {
            const std::uint32_t column = lane.group + (tensor_cores::fragment_columns * column_half);
            const float2 cells = make_float2(state[fragment][2 * column_half], state[fragment][(2 * column_half) + 1]);

            if (state_cell_pair_exists(key, column, key_dimension, tile)) {
                std::memcpy(__builtin_assume_aligned(&head_state[state_cell(key, column, key_dimension, tile)], sizeof(float2)), &cells, sizeof(cells));
            }
        }
    }
}

template <std::uint32_t StagedChunks>
__device__ inline void exchange_and_fold_projections(ChunkStaging<StagedChunks>& staging, ChunkProjections& projections)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    staging.warp_projections[warp][lane] = projections;
    __syncthreads();
    projections = staging.warp_projections[0][lane];

#pragma unroll
    for (std::uint32_t other_warp = 1; other_warp < warps_per_tile; ++other_warp) {
        tensor_cores::add_chunk_projections(projections, staging.warp_projections[other_warp][lane]);
    }
}

__device__ inline void derive_residuals(
    const StagedChunk& staged,
    const HeadCache& cache,
    const RowFragments& key_projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumns tile,
    RowFragments& residuals)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t element = 0; element < 4; ++element) {
            const std::uint32_t row = tensor_cores::accumulator_row(lane, row_fragment, element);
            const std::uint32_t column = tensor_cores::accumulator_column(lane, element);

            if (row < chunk.first_new_row) {
                residuals[row_fragment][element] = column < tile.column_count
                    ? staged.open_chunk_residuals[row][column]
                    : 0.0F;
            } else if (row < chunk.row_end) {
                residuals[row_fragment][element] = __fmul_rn(
                    staged.gates[row].beta,
                    __fsub_rn(
                        __bfloat162float(staged.values[row][column]),
                        __fmul_rn(staged.decays_since_chunk_start[row], key_projections[row_fragment][element])));
            } else {
                residuals[row_fragment][element] = 0.0F;
            }
        }
    }
}

struct ChunkRowFragments {
    bool new_rows[tensor_cores::row_fragments];
    bool rows_before_end[tensor_cores::row_fragments];
};

__device__ inline ChunkRowFragments chunk_row_fragments(const mist::DeltaRuleChunk chunk)
{
    ChunkRowFragments fragments {};

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
        const std::uint32_t first_row = row_fragment * tensor_cores::fragment_columns;

        fragments.new_rows[row_fragment] = chunk.first_new_row < first_row + tensor_cores::fragment_columns && chunk.row_end > first_row;
        fragments.rows_before_end[row_fragment] = chunk.row_end > first_row;
    }

    return fragments;
}

__device__ inline void store_row_fragment(
    const StagedChunk& staged,
    const HeadCache& cache,
    const HeadChunkInputs& inputs,
    const RowFragments& residuals,
    const RowFragments& deltas,
    const ChunkProjections& projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumns tile,
    const std::uint32_t row_fragment,
    __nv_bfloat16* const output_rows)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    Accumulator outputs;

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        outputs[element] = __fmul_rn(
            staged.decays_since_chunk_start[tensor_cores::accumulator_row(lane, row_fragment, element)], projections.onto_queries[row_fragment][element]);
    }

    tensor_cores::accumulate_outputs(outputs, deltas, staged.query_weights, lane, row_fragment, chunk.row_end);

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        const std::uint32_t row = tensor_cores::accumulator_row(lane, row_fragment, element);
        const std::uint32_t column = tensor_cores::accumulator_column(lane, element);

        if (row >= chunk.first_new_row && row < chunk.row_end && column < tile.column_count) {
            const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

            output_rows[(((token * inputs.value_head_count) + inputs.value_head) * cache.value_dimension) + tile.first_column + column] =
                __float2bfloat16_rn(outputs[element]);

            if (!mist::delta_rule_chunk_completes(chunk)) {
                cache.open_chunk.residuals[(static_cast<std::uint64_t>(row) * cache.value_dimension) + tile.first_column + column] =
                    residuals[row_fragment][element];
            }
        }
    }
}

/// Each warp stores the outputs, and while the chunk stays open the residuals, of the row fragment numbered as the warp.
__device__ inline void store_warp_rows(
    const StagedChunk& staged,
    const HeadCache& cache,
    const HeadChunkInputs& inputs,
    const RowFragments& residuals,
    const RowFragments& deltas,
    const ChunkProjections& projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumns tile,
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const ChunkRowFragments fragments = chunk_row_fragments(chunk);

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
        if (row_fragment == warp && fragments.new_rows[row_fragment]) {
            store_row_fragment(staged, cache, inputs, residuals, deltas, projections, chunk, tile, row_fragment, output_rows);
        }
    }
}

/// A chunk whose rows are all new in this launch, with its row range a constant the compiler folds into every row test.
__device__ inline mist::DeltaRuleChunk whole_chunk_of(const mist::DeltaRuleChunk chunk)
{
    return mist::DeltaRuleChunk {0, chunk_rows, chunk.first_new_token};
}

__device__ inline bool is_whole_chunk(const mist::DeltaRuleChunk chunk)
{
    return chunk.first_new_row == 0 && chunk.row_end == chunk_rows;
}

template <std::uint32_t StagedChunks>
__device__ __forceinline__ void compute_chunk(
    ChunkStaging<StagedChunks>& staging,
    const StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadCache& cache,
    const mist::DeltaRuleChunk chunk,
    const TileColumns tile,
    __nv_bfloat16* const outputs,
    Accumulator (&state)[tensor_cores::key_fragments_per_warp])
{
    const ChunkRowFragments fragments = chunk_row_fragments(chunk);
    ChunkProjections projections {};
    RowFragments residuals;
    RowFragments deltas;

    tensor_cores::project_warp_state(state, staged.keys, staged.queries, first_warp_key(), fragments.new_rows, projections);
    exchange_and_fold_projections(staging, projections);
    derive_residuals(staged, cache, projections.onto_keys, chunk, tile, residuals);
    tensor_cores::derive_deltas(residuals, staged.residual_weights, tensor_cores::fragment_lane(), chunk.row_end, fragments.rows_before_end, deltas);
    store_warp_rows(staged, cache, inputs, residuals, deltas, projections, chunk, tile, outputs);

    if (mist::delta_rule_chunk_completes(chunk)) {
        tensor_cores::advance_warp_state(
            state, deltas, staged.decays_to_chunk_end, staged.decays_since_chunk_start[chunk_rows - 1], staged.keys, first_warp_key());
    }
}

template <std::uint32_t StagedChunks>
__device__ __forceinline__ void derive_gated_delta_rule_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::ValueTokenRowColumnCount value_token_row_column_count,
    const mist::FirstValueColumn first_value_column,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::ResidualWeights<const float> residual_weights,
    const mist::QueryCoefficients<const float> query_coefficients,
    const mist::DecaysToChunkEnd<const float> decays_to_chunk_end,
    const mist::DecaysSinceChunkStart<const float> decays_since_chunk_start,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    const mist::RecurrentStateFragments<float* const> value_head_fragments,
    const mist::RecurrentStateFragments<__nv_bfloat16* const> open_chunk_key_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment first_value_head_fragment,
    const mist::FirstOpenChunkRowsFragment first_open_chunk_rows_fragment,
    const mist::FirstOpenChunkKeysFragment first_open_chunk_keys_fragment,
    const mist::MidSegmentSnapshotSaves mid_segment_snapshot_saves,
    __nv_bfloat16* const outputs)
{
    cudaGridDependencySynchronize();

    __shared__ ChunkStaging<StagedChunks> staging;

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence(
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_positions,
        token_count,
        sequence_slot_count,
        blockIdx.x);
    const std::uint32_t tiles_per_head = (value_dimension.value + tile_columns - 1) / tile_columns;
    const std::uint32_t value_head_count = gridDim.y / tiles_per_head;
    const std::uint32_t value_head = blockIdx.y / tiles_per_head;
    const std::uint32_t first_tile_column = (blockIdx.y % tiles_per_head) * tile_columns;
    const TileColumns tile {first_tile_column, value_dimension.value - first_tile_column < tile_columns ? value_dimension.value - first_tile_column : tile_columns};
    const std::uint32_t query_key_head = value_head / (value_head_count / query_key_head_count.value);
    const std::uint64_t sequence_fragments = static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const HeadChunkInputs inputs {
        HeadTokenRows {queries.elements, keys.elements, query_key_head, query_key_head_count.value, key_dimension.value},
        HeadValueColumns {
            values.elements,
            value_token_row_column_count.value,
            first_value_column.value + (static_cast<std::uint64_t>(value_head) * value_dimension.value)},
        token_gates,
        mist::DeltaRuleChunkCoefficientInputs {
            residual_weights.elements, query_coefficients.elements, decays_to_chunk_end.elements, decays_since_chunk_start.elements},
        value_head,
        value_head_count,
    };
    const HeadCache cache {
        value_head_fragments.elements[sequence_fragments + first_value_head_fragment.value + value_head],
        mist::delta_rule_open_chunk_rows(
            value_head_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head], value_dimension),
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + query_key_head],
        value_dimension.value,
    };
    const std::uint32_t chunk_count = mist::delta_rule_chunk_count(sequence);

    if (StagedChunks == 1 && chunk_count != 1) {
        __trap();
    }

    /// The catalogue's heads fill whole tiles of 128 keys, so a constant key dimension and tile width fold the staging and state
    /// predicates away; narrower heads take the general path with the same arithmetic.
    const auto run_chunks = [&](const HeadChunkInputs& run_inputs, const TileColumns run_tile, const std::uint32_t run_key_dimension) {
        const mist::MidSegmentSnapshotIndexRange snapshot_range = mist::mid_segment_snapshot_range_of(mid_segment_snapshot_saves, blockIdx.x);
        Accumulator state[tensor_cores::key_fragments_per_warp];
        bool state_advanced = false;
    
        if (run_key_dimension < tensor_cores::max_key_dimension) {
            zero_padded_key_columns(staging, run_key_dimension);
            __syncthreads();
        }
        load_warp_state(cache.state, run_key_dimension, run_tile, state);
        stage_chunk(staging.chunks[0], run_inputs, cache, mist::delta_rule_chunk(sequence, 0), run_tile);
        __pipeline_commit();
    
        std::uint32_t chunk_ordinal = 0;
    
        for (std::uint32_t pass_snapshot = snapshot_range.first; pass_snapshot <= snapshot_range.end; ++pass_snapshot) {
            const bool pass_ends_at_snapshot = pass_snapshot < snapshot_range.end;
            const std::uint32_t pass_chunk_end = pass_ends_at_snapshot
                ? mist::delta_rule_chunks_completed_by(sequence, mid_segment_snapshot_saves.snapshot_token_counts_in_segment[pass_snapshot])
                : chunk_count;
    
            if (pass_chunk_end < chunk_ordinal) {
                __trap();
            }
    
            for (; chunk_ordinal < pass_chunk_end; ++chunk_ordinal) {
                const mist::DeltaRuleChunk chunk = mist::delta_rule_chunk(sequence, chunk_ordinal);
    
                if (StagedChunks > 1 && chunk_ordinal + 1 < chunk_count) {
                    const mist::DeltaRuleChunk next_chunk = mist::delta_rule_chunk(sequence, chunk_ordinal + 1);
                    StagedChunk& next_staged = staging.chunks[(chunk_ordinal + 1) % StagedChunks];
    
                    if (is_whole_chunk(next_chunk)) {
                        stage_chunk(next_staged, run_inputs, cache, whole_chunk_of(next_chunk), run_tile);
                    } else {
                        stage_chunk(next_staged, run_inputs, cache, next_chunk, run_tile);
                    }
                }
    
                __pipeline_commit();
                __pipeline_wait_prior(StagedChunks - 1);
                __syncthreads();
    
                const StagedChunk& staged = staging.chunks[chunk_ordinal % StagedChunks];
    
                if (is_whole_chunk(chunk)) {
                    compute_chunk(staging, staged, run_inputs, cache, whole_chunk_of(chunk), run_tile, outputs, state);
                } else {
                    compute_chunk(staging, staged, run_inputs, cache, chunk, run_tile, outputs, state);
                }
    
                state_advanced = state_advanced || mist::delta_rule_chunk_completes(chunk);
                __syncthreads();
            }
    
            if (pass_ends_at_snapshot) {
                store_warp_state(
                    state,
                    run_key_dimension,
                    run_tile,
                    mist::mid_segment_snapshot_fragment_destination(
                        mid_segment_snapshot_saves, pass_snapshot, fragments_per_sequence_slot.value, first_value_head_fragment.value + value_head));
            }
        }
    
        if (state_advanced) {
            store_warp_state(state, run_key_dimension, run_tile, cache.state);
        }
    };

    if (key_dimension.value == tensor_cores::max_key_dimension && tile.column_count == tile_columns) {
        HeadChunkInputs full_tile_inputs = inputs;

        full_tile_inputs.token_rows.key_dimension = tensor_cores::max_key_dimension;
        run_chunks(full_tile_inputs, TileColumns {tile.first_column, tile_columns}, tensor_cores::max_key_dimension);
    } else {
        run_chunks(inputs, tile, key_dimension.value);
    }
}

}

#endif
