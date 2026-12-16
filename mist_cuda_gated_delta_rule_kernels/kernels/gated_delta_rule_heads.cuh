#ifndef MIST_GATED_DELTA_RULE_HEADS_CUH
#define MIST_GATED_DELTA_RULE_HEADS_CUH

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp16.h>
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
constexpr std::uint32_t bf16_per_largest_staged_copy = MIST_DELTA_RULE_LARGEST_STAGED_COPY_BYTES / sizeof(__nv_bfloat16);
constexpr std::uint32_t bf16_per_smallest_staged_copy = MIST_DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;

static_assert(bf16_per_smallest_staged_copy == sizeof(uint2) / sizeof(__nv_bfloat16));
static_assert(bf16_per_largest_staged_copy == sizeof(uint4) / sizeof(__nv_bfloat16));
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);
/// Four floats past each staged row of open-chunk residuals, so the rows 2t and 2t + 1 that the four threads of a lane group read start
/// 8t banks apart (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory": 32 banks of 4 bytes).
constexpr std::uint32_t staged_residual_row_floats = tile_columns + 4;

using tensor_cores::Accumulator;
using tensor_cores::RowFragments;
using tensor_cores::ChunkProjections;
using tensor_cores::StagedKeyDimensionRow;
using tensor_cores::StagedCoefficientRow;

struct StagedChunk {
    __align__(16) StagedKeyDimensionRow keys[chunk_rows];
    __align__(16) StagedKeyDimensionRow queries[chunk_rows];
    __align__(16) __nv_bfloat16 values[chunk_rows][tile_columns];
    __align__(16) StagedCoefficientRow residual_weights[chunk_rows];
    __align__(16) StagedCoefficientRow query_coefficients[chunk_rows];
    float decays_since_chunk_start[chunk_rows];
    __align__(16) mist::DeltaRuleTokenGate gates[chunk_rows];
    __align__(16) float open_chunk_residuals[chunk_rows][staged_residual_row_floats];
    float decays_to_chunk_end[chunk_rows];
};

/// A multi-token block copies the next chunk while it computes the current one.
constexpr std::uint32_t staged_chunks = 2;

struct ChunkStaging {
    StagedChunk chunks[staged_chunks];
    ChunkProjections warp_projections[warps_per_tile][mist::threads_per_warp];
};

struct HeadQueryKeyRows {
    const __nv_bfloat16* queries;
    const __nv_bfloat16* keys;
    std::uint32_t query_key_head;
    std::uint32_t query_key_head_count;
    std::uint32_t key_dimension;
};

struct HeadValueColumns {
    const __nv_bfloat16* values;
    std::uint64_t row_column_count;
    std::uint64_t head_first_column;
};

struct HeadChunkInputs {
    HeadQueryKeyRows query_key_rows;
    HeadValueColumns value_columns;
    const mist::DeltaRuleTokenGate* token_gates;
    mist::DeltaRuleChunkCoefficientInputs coefficients;
    std::uint32_t value_head;
    std::uint32_t value_head_count;
};

struct HeadRecurrentState {
    void* matrix;
    mist::DeltaRuleOpenChunkRows open_chunk;
    const __nv_bfloat16* open_chunk_keys;
    std::uint32_t value_dimension;
};

struct TileColumnRange {
    std::uint32_t first_column;
    std::uint32_t column_count;
};

__device__ inline std::uint32_t bf16_elements_per_copy(const bool vector_aligned)
{
    return vector_aligned ? bf16_per_largest_staged_copy : bf16_per_smallest_staged_copy;
}

__device__ inline void copy_bf16_elements_async(void* const destination, const void* const source, const std::uint32_t element_count)
{
    __pipeline_memcpy_async(destination, source, element_count * sizeof(__nv_bfloat16));
}

/// Zeroes the staged key and query columns past a key dimension below the staged maximum once: the state holds zeros there, and an
/// unwritten column could hold a NaN that a zero does not cancel. A row the chunk does not stage reaches only its own row's projections and outputs, which nothing reads or stores.
__device__ inline void zero_staged_columns_past_key_dimension(ChunkStaging& staging, const std::uint32_t key_dimension)
{
    const std::uint32_t padded_key_count = tensor_cores::max_key_dimension - key_dimension;

    for (StagedChunk& staged : staging.chunks) {
        for (std::uint32_t element = threadIdx.x; element < chunk_rows * padded_key_count; element += blockDim.x) {
            const std::uint32_t row = element / padded_key_count;
            const std::uint32_t column = key_dimension + (element % padded_key_count);

            staged.keys[row][column] = __float2bfloat16_rn(0.0F);
            staged.queries[row][column] = __float2bfloat16_rn(0.0F);
        }
    }
}

/// Stages the keys and queries of the new rows and, when the chunk completes and advances the state, the open chunk's keys.
__device__ inline void stage_key_and_query_rows(
    StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const mist::DeltaRuleChunk chunk)
{
    const HeadQueryKeyRows rows = inputs.query_key_rows;
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(rows.key_dimension % bf16_per_largest_staged_copy == 0);
    const std::uint32_t copies_per_row = rows.key_dimension / elements_per_copy;
    const std::uint32_t first_staged_row = mist::delta_rule_chunk_completes(chunk) ? 0 : chunk.first_new_row;
    const std::uint32_t staged_row_count = chunk.row_end - first_staged_row;

    for (std::uint32_t copy = threadIdx.x; copy < staged_row_count * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = first_staged_row + (copy / copies_per_row);
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;

        if (row < chunk.first_new_row) {
            copy_bf16_elements_async(
                &staged.keys[row][first_column],
                &recurrent_state.open_chunk_keys[(static_cast<std::uint64_t>(row) * rows.key_dimension) + first_column],
                elements_per_copy);
        } else {
            const std::uint64_t token_element =
                ((((static_cast<std::uint64_t>(chunk.first_new_token) + row - chunk.first_new_row) * rows.query_key_head_count) +
                  rows.query_key_head) *
                 rows.key_dimension) +
                first_column;

            copy_bf16_elements_async(&staged.keys[row][first_column], &rows.keys[token_element], elements_per_copy);
            copy_bf16_elements_async(&staged.queries[row][first_column], &rows.queries[token_element], elements_per_copy);
        }
    }
}

__device__ inline void stage_value_columns(StagedChunk& staged, const HeadChunkInputs& inputs, const mist::DeltaRuleChunk chunk, const TileColumnRange tile)
{
    const HeadValueColumns columns = inputs.value_columns;
    const std::uint32_t elements_per_copy = bf16_elements_per_copy(
        columns.row_column_count % bf16_per_largest_staged_copy == 0 && columns.head_first_column % bf16_per_largest_staged_copy == 0 &&
        tile.column_count % bf16_per_largest_staged_copy == 0);
    const std::uint32_t copies_per_row = tile.column_count / elements_per_copy;
    const std::uint32_t new_row_count = chunk.row_end - chunk.first_new_row;

    for (std::uint32_t copy = threadIdx.x; copy < new_row_count * copies_per_row; copy += blockDim.x) {
        const std::uint32_t row = chunk.first_new_row + (copy / copies_per_row);
        const std::uint32_t first_column = (copy % copies_per_row) * elements_per_copy;
        const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

        copy_bf16_elements_async(
            &staged.values[row][first_column],
            &columns.values[(token * columns.row_column_count) + columns.head_first_column + tile.first_column + first_column],
            elements_per_copy);
    }
}

/// Stages the residual weights of every row up to the last new one, the query coefficients, decays and gates of the new rows and, when the
/// chunk completes, the decays from each row to its end.
__device__ inline void stage_chunk_coefficients_and_gates(StagedChunk& staged, const HeadChunkInputs& inputs, const HeadRecurrentState& recurrent_state, const mist::DeltaRuleChunk chunk)
{
    constexpr std::uint32_t vectors_per_row = chunk_rows / floats_per_vector;
    const std::uint64_t first_new_row_token_value_head =
        (static_cast<std::uint64_t>(chunk.first_new_token) * inputs.value_head_count) + inputs.value_head;
    const auto token_value_head_of = [&](const std::uint32_t row) {
        return first_new_row_token_value_head + (static_cast<std::uint64_t>(row - chunk.first_new_row) * inputs.value_head_count);
    };

    for (std::uint32_t vector = threadIdx.x; vector < chunk.row_end * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::uint32_t first_column = (vector % vectors_per_row) * floats_per_vector;

        if (row < chunk.first_new_row) {
            __pipeline_memcpy_async(
                &staged.residual_weights[row][first_column],
                &recurrent_state.open_chunk.residual_weights[(static_cast<std::uint64_t>(row) * chunk_rows) + first_column],
                sizeof(float4));
        } else {
            const std::uint64_t first_coefficient = (token_value_head_of(row) * chunk_rows) + first_column;

            __pipeline_memcpy_async(
                &staged.residual_weights[row][first_column], &inputs.coefficients.residual_weights[first_coefficient], sizeof(float4));
            __pipeline_memcpy_async(
                &staged.query_coefficients[row][first_column], &inputs.coefficients.query_coefficients[first_coefficient], sizeof(float4));

            if (row == chunk_rows - 1) {
                __pipeline_memcpy_async(
                    &staged.decays_to_chunk_end[first_column], &inputs.coefficients.decays_to_chunk_end[first_coefficient], sizeof(float4));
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
__device__ inline void stage_open_chunk_residuals(StagedChunk& staged, const HeadRecurrentState& recurrent_state, const mist::DeltaRuleChunk chunk, const TileColumnRange tile)
{
    const std::uint32_t vectors_per_row = tile.column_count / floats_per_vector;

    for (std::uint32_t vector = threadIdx.x; vector < chunk.first_new_row * vectors_per_row; vector += blockDim.x) {
        const std::uint32_t row = vector / vectors_per_row;
        const std::uint32_t first_column = (vector % vectors_per_row) * floats_per_vector;

        __pipeline_memcpy_async(
            &staged.open_chunk_residuals[row][first_column],
            &recurrent_state.open_chunk.residuals[(static_cast<std::uint64_t>(row) * recurrent_state.value_dimension) + tile.first_column + first_column],
            sizeof(float4));
    }
}

__device__ __forceinline__ void stage_chunk(StagedChunk& staged, const HeadChunkInputs& inputs, const HeadRecurrentState& recurrent_state, const mist::DeltaRuleChunk chunk, const TileColumnRange tile)
{
    stage_open_chunk_residuals(staged, recurrent_state, chunk, tile);
    stage_key_and_query_rows(staged, inputs, recurrent_state, chunk);
    stage_value_columns(staged, inputs, chunk, tile);
    stage_chunk_coefficients_and_gates(staged, inputs, recurrent_state, chunk);
}

__device__ inline std::uint32_t first_warp_key()
{
    return (threadIdx.x / mist::threads_per_warp) * tensor_cores::keys_per_warp;
}

__device__ inline bool state_cell_pair_exists(const std::uint32_t key, const std::uint32_t column, const std::uint32_t key_dimension, const TileColumnRange tile)
{
    return key < key_dimension && column < tile.column_count;
}

__device__ inline std::uint64_t state_cell(const std::uint32_t key, const std::uint32_t column, const std::uint32_t key_dimension, const TileColumnRange tile)
{
    return (static_cast<std::uint64_t>(tile.first_column + column) * key_dimension) + key;
}

/// A whole tile of 128 keys by 16 columns is stored in the order its warps hold it, per warp, key fragment and lane the four cells of
/// an accumulator fragment, so that a warp reads 512 contiguous bytes per fragment; any other tile, with fewer keys or fewer columns, keeps its columns' keys contiguous.
__device__ inline bool tile_is_whole(const std::uint32_t key_dimension, const TileColumnRange tile)
{
    return key_dimension == tensor_cores::max_key_dimension && tile.column_count == tile_columns;
}

__device__ inline std::uint64_t whole_tile_lane_first_cell(const TileColumnRange tile, const std::uint32_t fragment)
{
    constexpr std::uint32_t cells_per_fragment = tensor_cores::mma_n * tensor_cores::mma_m;
    const std::uint32_t warp_fragment = ((threadIdx.x / mist::threads_per_warp) * tensor_cores::key_fragments_per_warp) + fragment;

    return (static_cast<std::uint64_t>(tile.first_column) * tensor_cores::max_key_dimension) +
           (static_cast<std::uint64_t>(warp_fragment) * cells_per_fragment) +
           (static_cast<std::uint64_t>(threadIdx.x % mist::threads_per_warp) * floats_per_vector);
}

constexpr float fp16_max_finite = 65504.0F;

__device__ inline float4 load_state_quad(const float* const ptr)
{
    float4 cells {};
    std::memcpy(&cells, __builtin_assume_aligned(ptr, sizeof(float4)), sizeof(cells));
    return cells;
}

__device__ inline float4 load_state_quad(const __half* const ptr)
{
    uint2 raw {};
    std::memcpy(&raw, __builtin_assume_aligned(ptr, sizeof(uint2)), sizeof(raw));
    __half2 low_pair {};
    __half2 high_pair {};
    std::memcpy(&low_pair, &raw.x, sizeof(low_pair));
    std::memcpy(&high_pair, &raw.y, sizeof(high_pair));
    const float2 low = __half22float2(low_pair);
    const float2 high = __half22float2(high_pair);
    return make_float4(low.x, low.y, high.x, high.y);
}

__device__ inline float2 load_state_pair(const float* const ptr)
{
    float2 cells {};
    std::memcpy(&cells, __builtin_assume_aligned(ptr, sizeof(float2)), sizeof(cells));
    return cells;
}

__device__ inline float2 load_state_pair(const __half* const ptr)
{
    std::uint32_t raw {};
    std::memcpy(&raw, __builtin_assume_aligned(ptr, sizeof(std::uint32_t)), sizeof(raw));
    __half2 pair {};
    std::memcpy(&pair, &raw, sizeof(pair));
    return __half22float2(pair);
}

__device__ inline void store_state_quad(float* const ptr, const float4 cells)
{
    std::memcpy(__builtin_assume_aligned(ptr, sizeof(float4)), &cells, sizeof(cells));
}

__device__ inline float clamp_fp16_preserving_nan(const float value)
{
    return isnan(value) ? value : fminf(fmaxf(value, -fp16_max_finite), fp16_max_finite);
}

__device__ inline void store_state_quad(__half* const ptr, const float4 cells)
{
    const float2 low = make_float2(clamp_fp16_preserving_nan(cells.x), clamp_fp16_preserving_nan(cells.y));
    const float2 high = make_float2(clamp_fp16_preserving_nan(cells.z), clamp_fp16_preserving_nan(cells.w));
    const __half2 low_pair = __float22half2_rn(low);
    const __half2 high_pair = __float22half2_rn(high);
    uint2 raw {};
    std::memcpy(&raw.x, &low_pair, sizeof(low_pair));
    std::memcpy(&raw.y, &high_pair, sizeof(high_pair));
    std::memcpy(__builtin_assume_aligned(ptr, sizeof(uint2)), &raw, sizeof(raw));
}

__device__ inline void store_state_pair(float* const ptr, const float2 cells)
{
    std::memcpy(__builtin_assume_aligned(ptr, sizeof(float2)), &cells, sizeof(cells));
}

__device__ inline void store_state_pair(__half* const ptr, const float2 cells)
{
    const float2 clamped = make_float2(clamp_fp16_preserving_nan(cells.x), clamp_fp16_preserving_nan(cells.y));
    const __half2 pair = __float22half2_rn(clamped);
    std::uint32_t raw {};
    std::memcpy(&raw, &pair, sizeof(pair));
    std::memcpy(__builtin_assume_aligned(ptr, sizeof(std::uint32_t)), &raw, sizeof(raw));
}

template <typename StateScalar = float>
__device__ inline void quantize_warp_state(Accumulator (&state)[tensor_cores::key_fragments_per_warp])
{
    if constexpr (std::is_same_v<StateScalar, __half>) {
#pragma unroll
        for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
            const float2 low = __half22float2(__float22half2_rn(make_float2(
                clamp_fp16_preserving_nan(state[fragment][0]),
                clamp_fp16_preserving_nan(state[fragment][1]))));
            const float2 high = __half22float2(__float22half2_rn(make_float2(
                clamp_fp16_preserving_nan(state[fragment][2]),
                clamp_fp16_preserving_nan(state[fragment][3]))));
            state[fragment][0] = low.x;
            state[fragment][1] = low.y;
            state[fragment][2] = high.x;
            state[fragment][3] = high.y;
        }
    }
}

template <typename StateScalar = float>
__device__ inline void load_warp_state(const void* const raw_head_state, const std::uint32_t key_dimension, const TileColumnRange tile, Accumulator (&state)[tensor_cores::key_fragments_per_warp])
{
    const auto* const head_state = static_cast<const StateScalar*>(raw_head_state);
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

    if (tile_is_whole(key_dimension, tile)) {
#pragma unroll
        for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
            const float4 cells = load_state_quad(&head_state[whole_tile_lane_first_cell(tile, fragment)]);
            state[fragment][0] = cells.x;
            state[fragment][1] = cells.y;
            state[fragment][2] = cells.z;
            state[fragment][3] = cells.w;
        }

        return;
    }

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
        const std::uint32_t key = first_warp_key() + (fragment * tensor_cores::mma_n) + (2 * lane.thread_in_group);

#pragma unroll
        for (std::size_t column_half = 0; column_half < 2; ++column_half) {
            const std::size_t column = lane.group + ((tensor_cores::mma_m / 2) * column_half);
            float2 cells = make_float2(0.0F, 0.0F);

            if (state_cell_pair_exists(key, column, key_dimension, tile)) {
                cells = load_state_pair(&head_state[state_cell(key, column, key_dimension, tile)]);
            }

            state[fragment][2 * column_half] = cells.x;
            state[fragment][(2 * column_half) + 1] = cells.y;
        }
    }
}

template <typename StateScalar = float>
__device__ inline void store_warp_state(const Accumulator (&state)[tensor_cores::key_fragments_per_warp], const std::uint32_t key_dimension, const TileColumnRange tile, void* const raw_head_state)
{
    auto* const head_state = static_cast<StateScalar*>(raw_head_state);
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

    if (tile_is_whole(key_dimension, tile)) {
#pragma unroll
        for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
            const float4 cells = make_float4(state[fragment][0], state[fragment][1], state[fragment][2], state[fragment][3]);

            store_state_quad(&head_state[whole_tile_lane_first_cell(tile, fragment)], cells);
        }

        return;
    }

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < tensor_cores::key_fragments_per_warp; ++fragment) {
        const std::uint32_t key = first_warp_key() + (fragment * tensor_cores::mma_n) + (2 * lane.thread_in_group);

#pragma unroll
        for (std::size_t column_half = 0; column_half < 2; ++column_half) {
            const std::size_t column = lane.group + ((tensor_cores::mma_m / 2) * column_half);
            const float2 cells = make_float2(state[fragment][2 * column_half], state[fragment][(2 * column_half) + 1]);

            if (state_cell_pair_exists(key, column, key_dimension, tile)) {
                store_state_pair(&head_state[state_cell(key, column, key_dimension, tile)], cells);
            }
        }
    }
}

__device__ inline void exchange_and_fold_projections(ChunkStaging& staging, ChunkProjections& projections)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane_index = threadIdx.x % mist::threads_per_warp;

    staging.warp_projections[warp][lane_index] = projections;
    __syncthreads();
    projections = staging.warp_projections[0][lane_index];

#pragma unroll
    for (std::uint32_t other_warp = 1; other_warp < warps_per_tile; ++other_warp) {
        tensor_cores::add_chunk_projections(projections, staging.warp_projections[other_warp][lane_index]);
    }
}

__device__ inline void derive_residuals(
    const StagedChunk& staged,
    const RowFragments& key_projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumnRange tile,
    RowFragments& residuals)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t element = 0; element < 4; ++element) {
            const std::uint32_t row = tensor_cores::accumulator_chunk_row(lane, row_fragment, element);
            const std::uint32_t column = tensor_cores::accumulator_state_column(lane, element);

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

/// A chunk's residuals R and its deltas V_new = T·R in the lanes' fragments.
struct ChunkResidualsAndDeltas {
    RowFragments residuals;
    RowFragments deltas;
};

struct RowFragmentContents {
    bool has_new_rows[tensor_cores::row_fragments];
    bool has_rows_before_row_end[tensor_cores::row_fragments];
};

__device__ inline RowFragmentContents row_fragment_contents(const mist::DeltaRuleChunk chunk)
{
    RowFragmentContents fragments {};

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
        const std::uint32_t first_row = row_fragment * tensor_cores::mma_n;

        fragments.has_new_rows[row_fragment] = chunk.first_new_row < first_row + tensor_cores::mma_n && chunk.row_end > first_row;
        fragments.has_rows_before_row_end[row_fragment] = chunk.row_end > first_row;
    }

    return fragments;
}

__device__ inline void derive_and_store_row_fragment(
    const StagedChunk& staged,
    const HeadRecurrentState& recurrent_state,
    const HeadChunkInputs& inputs,
    const ChunkResidualsAndDeltas& residuals_and_deltas,
    const ChunkProjections& projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumnRange tile,
    const std::uint32_t row_fragment,
    __nv_bfloat16* const output_rows,
    const bool cache_open_chunk)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    Accumulator outputs;

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        outputs[element] = __fmul_rn(
            staged.decays_since_chunk_start[tensor_cores::accumulator_chunk_row(lane, row_fragment, element)], projections.onto_queries[row_fragment][element]);
    }

    tensor_cores::accumulate_outputs(outputs, residuals_and_deltas.deltas, tensor_cores::staged_lane_row_coefficients(staged.query_coefficients, lane, row_fragment, chunk));

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        const std::uint32_t row = tensor_cores::accumulator_chunk_row(lane, row_fragment, element);
        const std::uint32_t column = tensor_cores::accumulator_state_column(lane, element);

        if (row >= chunk.first_new_row && row < chunk.row_end && column < tile.column_count) {
            const std::uint64_t token = chunk.first_new_token + row - chunk.first_new_row;

            output_rows[(((token * inputs.value_head_count) + inputs.value_head) * recurrent_state.value_dimension) + tile.first_column + column] =
                __float2bfloat16_rn(outputs[element]);

            if (cache_open_chunk) {
                recurrent_state.open_chunk.residuals[(static_cast<std::uint64_t>(row) * recurrent_state.value_dimension) + tile.first_column + column] =
                    residuals_and_deltas.residuals[row_fragment][element];
            }
        }
    }
}

/// Each warp stores the outputs, and while the chunk stays open the residuals, of the row fragment numbered as the warp.
__device__ inline void derive_and_store_warp_rows(
    const StagedChunk& staged,
    const HeadRecurrentState& recurrent_state,
    const HeadChunkInputs& inputs,
    const ChunkResidualsAndDeltas& residuals_and_deltas,
    const ChunkProjections& projections,
    const mist::DeltaRuleChunk chunk,
    const TileColumnRange tile,
    __nv_bfloat16* const output_rows,
    const bool cache_open_chunk)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const RowFragmentContents fragments = row_fragment_contents(chunk);

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
        if (row_fragment == warp && fragments.has_new_rows[row_fragment]) {
            derive_and_store_row_fragment(staged, recurrent_state, inputs, residuals_and_deltas, projections, chunk, tile, row_fragment, output_rows, cache_open_chunk);
        }
    }
}

/// A chunk whose rows are all new in this launch, with its row range a constant the compiler folds into every row test.
__device__ inline mist::DeltaRuleChunk with_constant_complete_row_range(const mist::DeltaRuleChunk chunk)
{
    return mist::DeltaRuleChunk {0, chunk_rows, chunk.first_new_token};
}

__device__ inline bool chunk_complete_and_all_new(const mist::DeltaRuleChunk chunk)
{
    return chunk.first_new_row == 0 && chunk.row_end == chunk_rows;
}

__device__ __forceinline__ void compute_chunk(
    ChunkStaging& staging,
    const StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const mist::DeltaRuleChunk chunk,
    const TileColumnRange tile,
    __nv_bfloat16* const output_rows,
    Accumulator (&state)[tensor_cores::key_fragments_per_warp],
    const bool cache_open_chunk)
{
    const RowFragmentContents fragments = row_fragment_contents(chunk);
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    ChunkProjections projections {};
    ChunkResidualsAndDeltas residuals_and_deltas {};

    tensor_cores::project_warp_state(
        state, tensor_cores::StagedProjectionRows {&staged.keys[0], &staged.queries[0]}, first_warp_key(), fragments.has_new_rows, projections);
    exchange_and_fold_projections(staging, projections);
    derive_residuals(staged, projections.onto_keys, chunk, tile, residuals_and_deltas.residuals);

    const tensor_cores::LaneRowCoefficients residual_weights[tensor_cores::row_fragments] = {
        tensor_cores::staged_lane_row_coefficients(staged.residual_weights, lane, 0, chunk),
        tensor_cores::staged_lane_row_coefficients(staged.residual_weights, lane, 1, chunk),
    };

    tensor_cores::derive_deltas(residuals_and_deltas.residuals, residual_weights, fragments.has_rows_before_row_end, residuals_and_deltas.deltas);
    derive_and_store_warp_rows(staged, recurrent_state, inputs, residuals_and_deltas, projections, chunk, tile, output_rows, cache_open_chunk);

    if (mist::delta_rule_chunk_completes(chunk)) {
        tensor_cores::advance_warp_state(
            state, residuals_and_deltas.deltas, staged.decays_to_chunk_end, staged.decays_since_chunk_start[chunk_rows - 1], staged.keys, first_warp_key());
    }
}


/// The value head and state columns of the block, and the query-key head that value head reads.
struct BlockValueTile {
    std::uint32_t value_head;
    std::uint32_t value_head_count;
    std::uint32_t query_key_head;
    TileColumnRange tile;
};

/// Independent of the block's sequence, so it is derived before the sequence's loads, whose latency its divisions can overlap.
__device__ inline BlockValueTile block_value_tile(const mist::QueryKeyHeadCount query_key_head_count, const mist::ValueDimension value_dimension)
{
    const std::uint32_t tiles_per_head = (value_dimension.value + tile_columns - 1) / tile_columns;
    const std::uint32_t value_head_count = gridDim.y / tiles_per_head;
    const std::uint32_t value_head = blockIdx.y / tiles_per_head;
    const std::uint32_t first_tile_column = (blockIdx.y % tiles_per_head) * tile_columns;

    return BlockValueTile {
        value_head,
        value_head_count,
        value_head / (value_head_count / query_key_head_count.value),
        TileColumnRange {
            first_tile_column, value_dimension.value - first_tile_column < tile_columns ? value_dimension.value - first_tile_column : tile_columns},
    };
}

struct SequenceValueTile {
    mist::DeltaRuleSequence sequence;
    TileColumnRange tile;
    HeadChunkInputs inputs;
    HeadRecurrentState recurrent_state;
};

/// The block's value tile in `sequence`, with its inputs and cached state.
__device__ inline SequenceValueTile sequence_value_tile(
    const BlockValueTile value_tile,
    const mist::DeltaRuleSequence sequence,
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
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    const mist::RecurrentStateFragments<float* const> value_head_fragments,
    const mist::RecurrentStateFragments<__nv_bfloat16* const> open_chunk_key_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment first_value_head_fragment,
    const mist::FirstOpenChunkRowsFragment first_open_chunk_rows_fragment,
    const mist::FirstOpenChunkKeysFragment first_open_chunk_keys_fragment
)
{
    const std::uint32_t value_head = value_tile.value_head;
    const std::uint32_t query_key_head = value_tile.query_key_head;
    const std::uint64_t sequence_fragments = static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const HeadChunkInputs inputs {
        HeadQueryKeyRows {queries.elements, keys.elements, query_key_head, query_key_head_count.value, key_dimension.value},
        HeadValueColumns {
            values.elements,
            value_token_row_column_count.value,
            first_value_column.value + (static_cast<std::uint64_t>(value_head) * value_dimension.value)},
        token_gates,
        mist::DeltaRuleChunkCoefficientInputs {
            residual_weights.elements, query_coefficients.elements, decays_to_chunk_end.elements, decays_since_chunk_start.elements},
        value_head,
        value_tile.value_head_count,
    };
    const HeadRecurrentState recurrent_state {
        value_head_fragments.elements[sequence_fragments + first_value_head_fragment.value + value_head],
        mist::delta_rule_open_chunk_rows(
            value_head_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head], value_dimension),
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + query_key_head],
        value_dimension.value,
    };

    return SequenceValueTile {sequence, value_tile.tile, inputs, recurrent_state};
}

/// Starts the copies of a chunk into a staging buffer, a complete chunk whose rows are all new with its row range constant.
__device__ __forceinline__ void stage_chunk_specializing_complete_new(StagedChunk& staged, const HeadChunkInputs& inputs, const HeadRecurrentState& recurrent_state, const mist::DeltaRuleChunk chunk, const TileColumnRange tile)
{
    if (chunk_complete_and_all_new(chunk)) {
        stage_chunk(staged, inputs, recurrent_state, with_constant_complete_row_range(chunk), tile);
    } else {
        stage_chunk(staged, inputs, recurrent_state, chunk, tile);
    }
}

/// Computes a staged chunk, a complete chunk whose rows are all new with its row range constant.
__device__ __forceinline__ void compute_chunk_specializing_complete_new(
    ChunkStaging& staging,
    const StagedChunk& staged,
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const mist::DeltaRuleChunk chunk,
    const TileColumnRange tile,
    __nv_bfloat16* const output_rows,
    Accumulator (&state)[tensor_cores::key_fragments_per_warp],
    const bool cache_open_chunk)
{
    if (chunk_complete_and_all_new(chunk)) {
        compute_chunk(staging, staged, inputs, recurrent_state, with_constant_complete_row_range(chunk), tile, output_rows, state, cache_open_chunk);
    } else {
        compute_chunk(staging, staged, inputs, recurrent_state, chunk, tile, output_rows, state, cache_open_chunk);
    }
}

/// Runs the sequence's chunks in passes, one per mid-segment snapshot and one for the rest, copying each next chunk while the current
/// one computes; the state is stored after each pass that ends at a snapshot and, once a chunk has advanced it, at the end.
template <typename StateScalar = float>
__device__ __forceinline__ void run_chunk_passes(
    ChunkStaging& staging,
    const mist::DeltaRuleSequence& sequence,
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const TileColumnRange tile,
    const std::uint32_t key_dimension,
    const mist::MidSegmentSnapshotSaves& mid_segment_snapshot_saves,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment first_value_head_fragment,
    __nv_bfloat16* const output_rows)
{
    const mist::MidSegmentSnapshotIndexRange snapshot_range = mist::mid_segment_snapshot_range_of(mid_segment_snapshot_saves, blockIdx.x);
    const std::uint32_t chunk_count = mist::delta_rule_chunk_count(sequence);
    Accumulator state[tensor_cores::key_fragments_per_warp];
    bool state_advanced = false;
    std::uint32_t chunk_ordinal = 0;
    mist::DeltaRuleChunk latest_staged_chunk = mist::delta_rule_chunk(sequence, 0);

    if (key_dimension < tensor_cores::max_key_dimension) {
        zero_staged_columns_past_key_dimension(staging, key_dimension);
        __syncthreads();
    }
    load_warp_state<StateScalar>(recurrent_state.matrix, key_dimension, tile, state);
    stage_chunk(staging.chunks[0], inputs, recurrent_state, latest_staged_chunk, tile);
    __pipeline_commit();

    for (std::uint32_t pass_snapshot = snapshot_range.first; pass_snapshot <= snapshot_range.end; ++pass_snapshot) {
        const bool pass_ends_at_snapshot = pass_snapshot < snapshot_range.end;
        const std::uint32_t pass_chunk_end = pass_ends_at_snapshot
            ? mist::delta_rule_chunks_completed_by(sequence, mid_segment_snapshot_saves.snapshot_token_counts_in_segment[pass_snapshot])
            : chunk_count;

        if (pass_chunk_end < chunk_ordinal) {
            __trap();
        }

        for (; chunk_ordinal < pass_chunk_end; ++chunk_ordinal) {
            const mist::DeltaRuleChunk computed_chunk = latest_staged_chunk;

            if (chunk_ordinal + 1 < chunk_count) {
                latest_staged_chunk = mist::delta_rule_chunk(sequence, chunk_ordinal + 1);
                stage_chunk_specializing_complete_new(staging.chunks[(chunk_ordinal + 1) % staged_chunks], inputs, recurrent_state, latest_staged_chunk, tile);
            }

            __pipeline_commit();
            __pipeline_wait_prior(staged_chunks - 1);
            __syncthreads();
            compute_chunk_specializing_complete_new(
                staging,
                staging.chunks[chunk_ordinal % staged_chunks],
                inputs,
                recurrent_state,
                computed_chunk,
                tile,
                output_rows,
                state,
                !mist::delta_rule_chunk_completes(computed_chunk));
            if (mist::delta_rule_chunk_completes(computed_chunk)) {
                state_advanced = true;
                if (chunk_ordinal + 1 < chunk_count) {
                    quantize_warp_state<StateScalar>(state);
                }
            }
            __syncthreads();
        }

        if (pass_ends_at_snapshot) {
            store_warp_state<StateScalar>(
                state,
                key_dimension,
                tile,
                mist::mid_segment_snapshot_fragment_destination(
                    mid_segment_snapshot_saves, pass_snapshot, fragments_per_sequence_slot.value, first_value_head_fragment.value + inputs.value_head));
        }
    }

    if (state_advanced) {
        store_warp_state<StateScalar>(state, key_dimension, tile, recurrent_state.matrix);
    }
}

template <typename StateScalar = float>
__device__ __forceinline__ void derive_gated_delta_rule_heads(
    ChunkStaging& staging,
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
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const BlockValueTile value_tile = block_value_tile(query_key_head_count, value_dimension);
    const mist::DeltaRuleSequence block_sequence = mist::delta_rule_sequence(
        sequence_token_starts, sequence_token_counts, sequence_slots, token_positions, token_count, sequence_slot_count, blockIdx.x);
    const SequenceValueTile sequence_tile = sequence_value_tile(
        value_tile,
        block_sequence,
        queries, keys, values, value_token_row_column_count, first_value_column, token_gates, residual_weights, query_coefficients, decays_to_chunk_end, decays_since_chunk_start, query_key_head_count, key_dimension, value_dimension, value_head_fragments, open_chunk_key_fragments, fragments_per_sequence_slot, first_value_head_fragment, first_open_chunk_rows_fragment, first_open_chunk_keys_fragment);
    const TileColumnRange tile = sequence_tile.tile;
    const HeadChunkInputs& inputs = sequence_tile.inputs;

    /// The catalogue's heads fill whole tiles of 128 keys, so a constant key dimension and tile width fold the staging and state
    /// predicates away; narrower heads take the general path with the same arithmetic.
    if (key_dimension.value == tensor_cores::max_key_dimension && tile.column_count == tile_columns) {
        HeadChunkInputs whole_tile_inputs = inputs;

        whole_tile_inputs.query_key_rows.key_dimension = tensor_cores::max_key_dimension;
        run_chunk_passes<StateScalar>(
            staging,
            sequence_tile.sequence,
            whole_tile_inputs,
            sequence_tile.recurrent_state,
            TileColumnRange {tile.first_column, tile_columns},
            tensor_cores::max_key_dimension,
            mid_segment_snapshot_saves,
            fragments_per_sequence_slot,
            first_value_head_fragment,
            output_rows);
    } else {
        run_chunk_passes<StateScalar>(
            staging,
            sequence_tile.sequence,
            inputs,
            sequence_tile.recurrent_state,
            tile,
            key_dimension.value,
            mid_segment_snapshot_saves,
            fragments_per_sequence_slot,
            first_value_head_fragment,
            output_rows);
    }
}

/// Runs a deferred speculative-verify sequence's chunks without overwriting its persistent recurrent state matrix,
/// caching only chunk 0's new open-chunk rows when chunk 0 begins before its final row so chunk-crossing rollbacks remain exact.
template <typename StateScalar = float>
__device__ __forceinline__ void run_deferred_chunk_passes(
    ChunkStaging& staging,
    const mist::DeltaRuleSequence& sequence,
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const TileColumnRange tile,
    const std::uint32_t key_dimension,
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t chunk_count = mist::delta_rule_chunk_count(sequence);
    const bool cache_first_chunk_open_rows = sequence.first_token_chunk_row < chunk_rows - 1U;
    Accumulator state[tensor_cores::key_fragments_per_warp];
    mist::DeltaRuleChunk latest_staged_chunk = mist::delta_rule_chunk(sequence, 0);

    if (key_dimension < tensor_cores::max_key_dimension) {
        zero_staged_columns_past_key_dimension(staging, key_dimension);
        __syncthreads();
    }
    load_warp_state<StateScalar>(recurrent_state.matrix, key_dimension, tile, state);
    stage_chunk(staging.chunks[0], inputs, recurrent_state, latest_staged_chunk, tile);
    __pipeline_commit();

    for (std::uint32_t chunk_ordinal = 0; chunk_ordinal < chunk_count; ++chunk_ordinal) {
        const mist::DeltaRuleChunk computed_chunk = latest_staged_chunk;

        if (chunk_ordinal + 1 < chunk_count) {
            latest_staged_chunk = mist::delta_rule_chunk(sequence, chunk_ordinal + 1);
            stage_chunk_specializing_complete_new(
                staging.chunks[(chunk_ordinal + 1) % staged_chunks], inputs, recurrent_state, latest_staged_chunk, tile);
        }

        __pipeline_commit();
        __pipeline_wait_prior(staged_chunks - 1);
        __syncthreads();
        compute_chunk_specializing_complete_new(
            staging,
            staging.chunks[chunk_ordinal % staged_chunks],
            inputs,
            recurrent_state,
            computed_chunk,
            tile,
            output_rows,
            state,
            chunk_ordinal == 0 && cache_first_chunk_open_rows);
        if (mist::delta_rule_chunk_completes(computed_chunk) && chunk_ordinal + 1 < chunk_count) {
            quantize_warp_state<StateScalar>(state);
        }
        __syncthreads();
    }
}

template <typename StateScalar = float>
__device__ __forceinline__ void derive_gated_delta_rule_heads_deferred(
    ChunkStaging& staging,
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
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const BlockValueTile value_tile = block_value_tile(query_key_head_count, value_dimension);
    const mist::DeltaRuleSequence block_sequence = mist::delta_rule_sequence_deferred(
        sequence_token_starts, sequence_token_counts, sequence_slots, token_positions, token_count, sequence_slot_count, blockIdx.x);
    const SequenceValueTile sequence_tile = sequence_value_tile(
        value_tile,
        block_sequence,
        queries,
        keys,
        values,
        value_token_row_column_count,
        first_value_column,
        token_gates,
        residual_weights,
        query_coefficients,
        decays_to_chunk_end,
        decays_since_chunk_start,
        query_key_head_count,
        key_dimension,
        value_dimension,
        value_head_fragments,
        open_chunk_key_fragments,
        fragments_per_sequence_slot,
        first_value_head_fragment,
        first_open_chunk_rows_fragment,
        first_open_chunk_keys_fragment);
    const TileColumnRange tile = sequence_tile.tile;
    const HeadChunkInputs& inputs = sequence_tile.inputs;

    if (key_dimension.value == tensor_cores::max_key_dimension && tile.column_count == tile_columns) {
        HeadChunkInputs whole_tile_inputs = inputs;

        whole_tile_inputs.query_key_rows.key_dimension = tensor_cores::max_key_dimension;
        run_deferred_chunk_passes<StateScalar>(
            staging,
            sequence_tile.sequence,
            whole_tile_inputs,
            sequence_tile.recurrent_state,
            TileColumnRange {tile.first_column, tile_columns},
            tensor_cores::max_key_dimension,
            output_rows);
    } else {
        run_deferred_chunk_passes<StateScalar>(
            staging,
            sequence_tile.sequence,
            inputs,
            sequence_tile.recurrent_state,
            tile,
            key_dimension.value,
            output_rows);
    }
}


/// What a decode block stages: the warps' projections to add, and at a chunk's last row its keys and decays for the state update.
struct OneNewRowStaging {
    tensor_cores::Accumulator warp_projections[warps_per_tile][mist::threads_per_warp];
    __align__(16) StagedKeyDimensionRow keys[chunk_rows];
    float decays_to_chunk_end[chunk_rows];
};

/// The only new row of a decode block's chunk, and the B columns of one `mma.sync` its key and query project in: an output column
/// depends on its own B column alone, so the key takes column p mod 8 and the query its neighbour in the same lane.
struct OneNewRow {
    mist::DeltaRuleChunk chunk;
    std::uint32_t row_fragment;
    std::uint32_t key_b_column;
    std::uint32_t query_b_column;
    std::uint64_t token_value_head;
    std::uint64_t token_query_key_head_first_element;
};

/// The new row's decay since its chunk's start and its β.
struct NewRowDecayAndBeta {
    float decay_since_chunk_start;
    float beta;
};

__device__ inline OneNewRow one_new_row_of(const SequenceValueTile& sequence_tile)
{
    const mist::DeltaRuleChunk chunk = mist::delta_rule_chunk(sequence_tile.sequence, 0);
    const std::uint32_t key_b_column = chunk.first_new_row % tensor_cores::mma_n;
    const std::uint64_t token = chunk.first_new_token;
    const HeadQueryKeyRows& rows = sequence_tile.inputs.query_key_rows;

    return OneNewRow {
        chunk,
        chunk.first_new_row / tensor_cores::mma_n,
        key_b_column,
        key_b_column ^ 1U,
        (token * sequence_tile.inputs.value_head_count) + sequence_tile.inputs.value_head,
        ((token * rows.query_key_head_count) + rows.query_key_head) * rows.key_dimension,
    };
}

/// A lane holds the new row's outputs when its accumulator chunk rows, 2t and 2t + 1, include the key's B column.
__device__ inline bool lane_holds_new_row(const tensor_cores::FragmentLane lane, const OneNewRow& new_row)
{
    return lane.thread_in_group == new_row.key_b_column / 2;
}

__device__ inline std::uint32_t loaded_bf16_pair(const __nv_bfloat16* const first)
{
    std::uint32_t pair = 0;

    std::memcpy(&pair, __builtin_assume_aligned(first, sizeof(pair)), sizeof(pair));

    return pair;
}

/// Element `index` of an accumulator, picked without indexing registers at run time.
__device__ inline float selected_element(const Accumulator& accumulator, const std::uint32_t index)
{
    float selected = 0.0F;

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        selected = element == index ? accumulator[element] : selected;
    }

    return selected;
}

__device__ inline void set_selected_element(Accumulator& accumulator, const std::uint32_t index, const float value)
{
#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        accumulator[element] = element == index ? value : accumulator[element];
    }
}

/// The new row's key and query as B operands of the warp's K steps, loaded straight into the lanes of their columns; zeros elsewhere.
__device__ inline void load_projection_operands(
    const HeadQueryKeyRows& rows,
    const OneNewRow& new_row,
    const std::uint32_t key_dimension,
    std::uint32_t (&operands)[tensor_cores::k_steps_per_warp][2])
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    const __nv_bfloat16* const projection_rows = lane.group == new_row.key_b_column ? rows.keys : rows.queries;
    const bool lane_loads_row = lane.group == new_row.key_b_column || lane.group == new_row.query_b_column;

#pragma unroll
    for (std::size_t step = 0; step < tensor_cores::k_steps_per_warp; ++step) {
#pragma unroll
        for (std::size_t half = 0; half < 2; ++half) {
            const std::size_t key = first_warp_key() + (step * tensor_cores::mma_k) + (half * (tensor_cores::mma_k / 2)) +
                                    (static_cast<std::size_t>(2) * lane.thread_in_group);

            operands[step][half] =
                lane_loads_row && key < key_dimension ? loaded_bf16_pair(&projection_rows[new_row.token_query_key_head_first_element + key]) : 0U;
        }
    }
}

/// The residual weights of the rows up to the new one in the lanes' fragments: earlier rows' from the open chunk, the new row's from
/// its token, zeros past it.
__device__ inline void load_residual_weights(
    const HeadChunkInputs& inputs,
    const HeadRecurrentState& recurrent_state,
    const OneNewRow& new_row,
    tensor_cores::LaneRowCoefficients (&weights)[tensor_cores::row_fragments])
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    const std::uint32_t new_row_index = new_row.chunk.first_new_row;

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
        const std::uint32_t row = (row_fragment * tensor_cores::mma_n) + lane.group;
        const float* const weight_row = row < new_row_index ? &recurrent_state.open_chunk.residual_weights[static_cast<std::uint64_t>(row) * chunk_rows]
                                                            : &inputs.coefficients.residual_weights[new_row.token_value_head * chunk_rows];

        weights[row_fragment] = row <= new_row_index ? tensor_cores::lane_row_coefficients(weight_row, lane) : tensor_cores::LaneRowCoefficients {};
    }
}

/// The new row's query coefficients in the lanes of its key's column, the column its outputs accumulate in.
__device__ inline tensor_cores::LaneRowCoefficients load_query_coefficients(const HeadChunkInputs& inputs, const OneNewRow& new_row)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

    return lane.group == new_row.key_b_column
        ? tensor_cores::lane_row_coefficients(&inputs.coefficients.query_coefficients[new_row.token_value_head * chunk_rows], lane)
        : tensor_cores::LaneRowCoefficients {};
}

/// The open chunk's residuals of the rows before the new one in the lanes' fragments, zeros from the new row on.
__device__ inline void load_open_chunk_residuals(const HeadRecurrentState& recurrent_state, const TileColumnRange tile, const OneNewRow& new_row, RowFragments& residuals)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t element = 0; element < 4; ++element) {
            const std::uint32_t row = tensor_cores::accumulator_chunk_row(lane, row_fragment, element);
            const std::uint32_t column = tensor_cores::accumulator_state_column(lane, element);

            residuals[row_fragment][element] = row < new_row.chunk.first_new_row && column < tile.column_count
                ? recurrent_state.open_chunk.residuals[(static_cast<std::uint64_t>(row) * recurrent_state.value_dimension) + tile.first_column + column]
                : 0.0F;
        }
    }
}

/// The new row's values of the lane's two columns, in a lane that holds the new row.
__device__ inline void load_new_row_values(const HeadValueColumns& columns, const TileColumnRange tile, const OneNewRow& new_row, float (&values)[2])
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();
    const bool lane_holds_row = lane_holds_new_row(lane, new_row);
    const std::uint64_t token_first_value =
        (static_cast<std::uint64_t>(new_row.chunk.first_new_token) * columns.row_column_count) + columns.head_first_column + tile.first_column;

#pragma unroll
    for (std::uint32_t column_half = 0; column_half < 2; ++column_half) {
        const std::uint32_t column = lane.group + ((tensor_cores::mma_m / 2) * column_half);

        values[column_half] = lane_holds_row && column < tile.column_count ? __bfloat162float(columns.values[token_first_value + column]) : 0.0F;
    }
}

/// The state's projections onto the new row's key and query: each warp chains its keys, then the warps' chains add in warp order.
__device__ inline void project_state_onto_new_row(
    OneNewRowStaging& staging,
    const Accumulator (&state)[tensor_cores::key_fragments_per_warp],
    const std::uint32_t (&operands)[tensor_cores::k_steps_per_warp][2],
    Accumulator& key_and_query_projections)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane_index = threadIdx.x % mist::threads_per_warp;
    Accumulator& staged_projection = staging.warp_projections[warp][lane_index];

#pragma unroll
    for (std::size_t step = 0; step < tensor_cores::k_steps_per_warp; ++step) {
        tensor_cores::accumulate_split_a(
            key_and_query_projections, tensor_cores::split_a_fragment(state[2 * step], state[(2 * step) + 1]), operands[step][0], operands[step][1]);
    }

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        staged_projection[element] = key_and_query_projections[element];
    }

    __syncthreads();

#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        key_and_query_projections[element] = staging.warp_projections[0][lane_index][element];
    }

#pragma unroll
    for (std::uint32_t other_warp = 1; other_warp < warps_per_tile; ++other_warp) {
        tensor_cores::add_accumulator(key_and_query_projections, staging.warp_projections[other_warp][lane_index]);
    }
}

/// The new row's residuals β(v − Γ_p·Sk), Γ_p its decay since the chunk start, into the fragment elements of the lanes that hold it.
__device__ inline void set_new_row_residuals(
    const Accumulator& key_and_query_projections, const float (&values)[2], const NewRowDecayAndBeta decay_and_beta, const OneNewRow& new_row, RowFragments& residuals)
{
    if (!lane_holds_new_row(tensor_cores::fragment_lane(), new_row)) {
        return;
    }

#pragma unroll
    for (std::uint32_t column_half = 0; column_half < 2; ++column_half) {
        const std::uint32_t element = (2 * column_half) + (new_row.key_b_column % 2);
        const float residual =
            __fmul_rn(decay_and_beta.beta, __fsub_rn(values[column_half], __fmul_rn(decay_and_beta.decay_since_chunk_start, selected_element(key_and_query_projections, element))));

#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < tensor_cores::row_fragments; ++row_fragment) {
            if (row_fragment == new_row.row_fragment) {
                set_selected_element(residuals[row_fragment], element, residual);
            }
        }
    }
}

/// The new row's outputs Γ_p·Sq + Σ_e (Γ_p/Γ_e)(q·k_e)·V_new,e in the elements of its key's B column, from the query's projection in the neighbouring one.
__device__ inline void derive_new_row_outputs(
    const Accumulator& key_and_query_projections,
    const RowFragments& deltas,
    const tensor_cores::LaneRowCoefficients& query_coefficients,
    const OneNewRow& new_row,
    const float decay_since_chunk_start,
    Accumulator& outputs)
{
    const std::uint32_t key_element = new_row.key_b_column % 2;
    const std::uint32_t query_element = new_row.query_b_column % 2;

    set_selected_element(outputs, key_element, __fmul_rn(decay_since_chunk_start, selected_element(key_and_query_projections, query_element)));
    set_selected_element(outputs, 2 + key_element, __fmul_rn(decay_since_chunk_start, selected_element(key_and_query_projections, 2 + query_element)));
    tensor_cores::accumulate_outputs(outputs, deltas, query_coefficients);
}

/// Warp 0's lanes that hold the new row store its outputs and, while the chunk stays open, its residuals.
__device__ inline void store_new_row(
    const HeadRecurrentState& recurrent_state,
    const TileColumnRange tile,
    const OneNewRow& new_row,
    const Accumulator& outputs,
    const RowFragments& residuals,
    __nv_bfloat16* const output_rows)
{
    const tensor_cores::FragmentLane lane = tensor_cores::fragment_lane();

    if (threadIdx.x / mist::threads_per_warp != 0 || !lane_holds_new_row(lane, new_row)) {
        return;
    }

    const std::uint64_t first_output = (new_row.token_value_head * recurrent_state.value_dimension) + tile.first_column;
    const std::uint64_t first_residual = (static_cast<std::uint64_t>(new_row.chunk.first_new_row) * recurrent_state.value_dimension) + tile.first_column;

#pragma unroll
    for (std::uint32_t column_half = 0; column_half < 2; ++column_half) {
        const std::uint32_t column = lane.group + ((tensor_cores::mma_m / 2) * column_half);
        const std::uint32_t element = (2 * column_half) + (new_row.key_b_column % 2);

        if (column < tile.column_count) {
            output_rows[first_output + column] = __float2bfloat16_rn(selected_element(outputs, element));

            if (!mist::delta_rule_chunk_completes(new_row.chunk)) {
                recurrent_state.open_chunk.residuals[first_residual + column] = selected_element(residuals[new_row.row_fragment == 0 ? 0 : 1], element);
            }
        }
    }
}

/// At its chunk's last row the new row stages the chunk's keys and decays, advances the state by the chunk and stores it.
template <typename StateScalar = float>
__device__ inline void advance_and_store_state(
    OneNewRowStaging& staging,
    const SequenceValueTile& sequence_tile,
    const OneNewRow& new_row,
    const std::uint32_t key_dimension,
    const NewRowDecayAndBeta decay_and_beta,
    const RowFragments& deltas,
    Accumulator (&state)[tensor_cores::key_fragments_per_warp])
{
    const std::uint32_t new_row_index = new_row.chunk.first_new_row;
    const std::uint32_t padded_key_count = tensor_cores::max_key_dimension - key_dimension;

    for (std::uint32_t element = threadIdx.x; element < chunk_rows * key_dimension; element += blockDim.x) {
        const std::uint32_t row = element / key_dimension;
        const std::uint32_t key = element % key_dimension;

        staging.keys[row][key] = row < new_row_index ? sequence_tile.recurrent_state.open_chunk_keys[(static_cast<std::uint64_t>(row) * key_dimension) + key]
                                                     : sequence_tile.inputs.query_key_rows.keys[new_row.token_query_key_head_first_element + key];
    }

    for (std::uint32_t element = threadIdx.x; element < chunk_rows * padded_key_count; element += blockDim.x) {
        staging.keys[element / padded_key_count][key_dimension + (element % padded_key_count)] = __float2bfloat16_rn(0.0F);
    }

    for (std::uint32_t row = threadIdx.x; row < chunk_rows; row += blockDim.x) {
        staging.decays_to_chunk_end[row] = sequence_tile.inputs.coefficients.decays_to_chunk_end[(new_row.token_value_head * chunk_rows) + row];
    }

    __syncthreads();
    tensor_cores::advance_warp_state(state, deltas, staging.decays_to_chunk_end, decay_and_beta.decay_since_chunk_start, staging.keys, first_warp_key());
    store_warp_state<StateScalar>(state, key_dimension, sequence_tile.tile, sequence_tile.recurrent_state.matrix);
}

/// Row p of a chunk alone, as the chunk kernel computes it: the key and query of the row project in the B columns p mod 8 and its
/// neighbour of one chain (an output column depends on its own B column alone), and every other operand loads into the lanes'
/// fragments directly, with zeros past row p.
template <typename StateScalar = float>
__device__ __forceinline__ void derive_one_new_row(
    OneNewRowStaging& staging,
    const SequenceValueTile& sequence_tile,
    const std::uint32_t key_dimension,
    __nv_bfloat16* const output_rows)
{
    const OneNewRow new_row = one_new_row_of(sequence_tile);
    const HeadChunkInputs& inputs = sequence_tile.inputs;
    Accumulator state[tensor_cores::key_fragments_per_warp];
    std::uint32_t projection_operands[tensor_cores::k_steps_per_warp][2];
    tensor_cores::LaneRowCoefficients residual_weights[tensor_cores::row_fragments];
    RowFragments residuals;
    float new_row_values[2];

    load_warp_state<StateScalar>(sequence_tile.recurrent_state.matrix, key_dimension, sequence_tile.tile, state);
    load_projection_operands(inputs.query_key_rows, new_row, key_dimension, projection_operands);
    load_residual_weights(inputs, sequence_tile.recurrent_state, new_row, residual_weights);

    const tensor_cores::LaneRowCoefficients query_coefficients = load_query_coefficients(inputs, new_row);

    load_open_chunk_residuals(sequence_tile.recurrent_state, sequence_tile.tile, new_row, residuals);

    const NewRowDecayAndBeta decay_and_beta {
        inputs.coefficients.decays_since_chunk_start[new_row.token_value_head], inputs.token_gates[new_row.token_value_head].beta};

    load_new_row_values(inputs.value_columns, sequence_tile.tile, new_row, new_row_values);

    Accumulator key_and_query_projections {};

    project_state_onto_new_row(staging, state, projection_operands, key_and_query_projections);
    set_new_row_residuals(key_and_query_projections, new_row_values, decay_and_beta, new_row, residuals);

    const bool row_fragment_has_rows_before_row_end[tensor_cores::row_fragments] = {true, new_row.chunk.first_new_row >= tensor_cores::mma_n};
    RowFragments deltas;
    Accumulator outputs {};

    tensor_cores::derive_deltas(residuals, residual_weights, row_fragment_has_rows_before_row_end, deltas);
    derive_new_row_outputs(key_and_query_projections, deltas, query_coefficients, new_row, decay_and_beta.decay_since_chunk_start, outputs);
    store_new_row(sequence_tile.recurrent_state, sequence_tile.tile, new_row, outputs, residuals, output_rows);

    if (mist::delta_rule_chunk_completes(new_row.chunk)) {
        advance_and_store_state<StateScalar>(staging, sequence_tile, new_row, key_dimension, decay_and_beta, deltas, state);
    }
}

}

#endif
