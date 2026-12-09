#ifndef MIST_ATTEND_HEADS_CUH
#define MIST_ATTEND_HEADS_CUH

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuda/std/limits>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <vector_types.h>

#include <cute/arch/mma_sm80.hpp>

#include "kernel_arguments.cuh"
#include "kv_cache_element.cuh"
#include "kv_cell.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace mist {

using AttentionMmaInstruction = cute::SM80_16x8x16_F32BF16BF16F32_TN;

constexpr std::uint32_t attention_mma_rows = MIST_ATTENTION_MMA_ROWS;
constexpr std::uint32_t attention_mma_columns = MIST_ATTENTION_MMA_COLUMNS;
/// The K extent of `SM80_16x8x16_F32BF16BF16F32_TN` (`Shape_MNK` in the vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
constexpr std::uint32_t attention_mma_k = MIST_ATTENTION_MMA_K;
/// Lanes of one quad, the 4 of the 4 × 8 lane shape of the accumulator layout `SM80_16x8_Row` (vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
constexpr std::uint32_t attention_lanes_per_quad = 4;
/// F32 accumulators of one lane: `DRegisters = float[4]` of `SM80_16x8x16_F32BF16BF16F32_TN` (vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp`).
constexpr std::uint32_t attention_mma_accumulators_per_lane = 4;
constexpr std::uint32_t attention_key_tile_keys = MIST_ATTENTION_KEY_TILE_KEYS;
constexpr std::uint32_t attention_key_split_keys = MIST_ATTENTION_KEY_SPLIT_KEYS;
constexpr std::uint32_t attention_query_tile_max_tokens = MIST_ATTENTION_QUERY_TILE_MAX_TOKENS;
constexpr std::uint32_t attention_max_head_dimension = MIST_ATTENTION_MAX_HEAD_DIMENSION;
constexpr std::uint32_t attention_warps = MIST_ATTENTION_WARPS;
constexpr std::uint32_t attention_threads = attention_warps * threads_per_warp;
constexpr std::uint32_t attention_keys_per_warp = attention_key_tile_keys / attention_warps;
constexpr std::uint32_t attention_score_column_tiles_per_warp = attention_keys_per_warp / attention_mma_columns;
constexpr std::uint32_t attention_value_mma_k_steps = attention_key_tile_keys / attention_mma_k;
constexpr std::uint32_t attention_max_value_column_tiles_per_warp =
    attention_max_head_dimension / attention_warps / attention_mma_columns;
/// BF16 elements of one 32-bit operand register, which are also the two adjacent columns each lane holds of a row in the accumulator layout `SM80_16x8_Row` (vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
constexpr std::uint32_t attention_elements_per_operand_word = 2;
constexpr std::uint32_t attention_mma_half_k = attention_mma_k / 2;
/// Rows each lane holds, 8 apart, in the accumulator layout `SM80_16x8_Row` (vendored CUTLASS v4.8.1 `cute/atom/mma_traits_sm80.hpp`).
constexpr std::uint32_t attention_rows_per_lane = 2;
constexpr std::uint32_t attention_lane_row_stride = attention_mma_rows / attention_rows_per_lane;
constexpr std::uint32_t bf16_element_bits = static_cast<std::uint32_t>(cuda::std::numeric_limits<unsigned short>::digits);

static_assert(attention_keys_per_warp % attention_mma_columns == 0);
static_assert(attention_key_tile_keys % attention_mma_k == 0);
static_assert(attention_max_head_dimension % (attention_warps * attention_mma_columns) == 0);
static_assert(attention_threads >= attention_key_tile_keys);
static_assert(attention_key_tile_keys % attention_query_tile_max_tokens == 0);
static_assert(attention_key_split_keys % attention_key_tile_keys == 0);

template <typename Element>
constexpr std::uint32_t elements_per_vector_copy = sizeof(uint4) / sizeof(Element);

template <typename Element>
constexpr std::uint32_t staged_head_row_element_pitch = attention_max_head_dimension + elements_per_vector_copy<Element>;

constexpr std::uint32_t staged_score_exponential_row_element_pitch = attention_key_tile_keys + elements_per_vector_copy<__nv_bfloat16>;

using AttentionAccumulators = float[attention_mma_accumulators_per_lane];

template <typename Element>
using StagedHeadRows = Element[attention_key_tile_keys][staged_head_row_element_pitch<Element>];

template <typename Element, std::uint32_t RowBlocks>
struct alignas(sizeof(uint4)) AttendHeadsStaging {
    __nv_bfloat16 queries[RowBlocks][attention_mma_rows][staged_head_row_element_pitch<__nv_bfloat16>];
    StagedHeadRows<Element> key_rows;
    StagedHeadRows<Element> value_rows;
    __nv_bfloat16 score_exponentials[RowBlocks][attention_mma_rows][staged_score_exponential_row_element_pitch];
    std::uint64_t cell_element_offsets[attention_key_tile_keys];
    float warp_row_score_maxima[RowBlocks][attention_warps][attention_mma_rows];
    bool folds_key_split_partials;
};

struct AttentionBlockRows {
    std::uint32_t tile_first_token;
    std::uint32_t first_row_in_tile;
    std::uint32_t row_count;
    std::uint32_t query_heads_per_key_value_head;
    std::uint32_t key_value_head;
};

struct AttentionLaneRows {
    std::uint32_t positions[attention_rows_per_lane];
    std::uint64_t query_tensor_rows[attention_rows_per_lane];
    bool in_block[attention_rows_per_lane];
};

struct AttentionRowStates {
    float score_maxima[attention_rows_per_lane];
    AttentionAccumulators weighted_values[attention_max_value_column_tiles_per_warp];
    AttentionAccumulators weight_sums;
};

struct KeyValueHeadCellAddressing {
    const std::uint32_t* page_table;
    PageTableEntryCount page_table_entry_count;
    PageTableOffset page_table_offset;
    TokensPerPage tokens_per_page;
    KvPageCount kv_page_count;
    ElementsPerKvPage elements_per_kv_page;
    CellElementCount cell_element_count;
    std::uint64_t head_first_element;
};

struct KeyTile {
    std::uint32_t first_position;
    std::uint32_t staged_key_count;
};

__device__ inline bool starts_key_split(const KeyTile key_tile)
{
    return key_tile.first_position % attention_key_split_keys == 0;
}

__device__ inline KeyTile key_tile_at(const std::uint32_t first_position, const std::uint32_t last_attended_position)
{
    return KeyTile {first_position, min(attention_key_tile_keys, last_attended_position - first_position + 1)};
}

__device__ inline std::uint32_t lane_of_thread()
{
    return threadIdx.x % threads_per_warp;
}

__device__ inline std::uint32_t warp_in_row_block()
{
    return (threadIdx.x / threads_per_warp) % attention_warps;
}

template <std::uint32_t RowBlocks>
__device__ inline std::uint32_t row_block_of_warp()
{
    return RowBlocks == 1 ? 0 : threadIdx.x / attention_threads;
}

__device__ inline std::uint32_t quad_of_lane()
{
    return lane_of_thread() / attention_lanes_per_quad;
}

__device__ inline std::uint32_t lane_in_quad()
{
    return lane_of_thread() % attention_lanes_per_quad;
}

__device__ inline std::uint32_t paired_elements_word(const __nv_bfloat16 lower, const __nv_bfloat16 upper)
{
    return static_cast<std::uint32_t>(__bfloat16_as_ushort(lower)) |
           (static_cast<std::uint32_t>(__bfloat16_as_ushort(upper)) << bf16_element_bits);
}

__device__ inline std::uint32_t adjacent_elements_word(const __nv_bfloat16* const first_element)
{
    std::uint32_t word = 0;

    std::memcpy(&word, __builtin_assume_aligned(first_element, sizeof(word)), sizeof(word));

    return word;
}

__device__ inline __nv_bfloat16 bf16_without_kv_scale_of(const __nv_bfloat16 element)
{
    return element;
}

__device__ inline __nv_bfloat16 bf16_without_kv_scale_of(const __nv_fp8_e4m3 element)
{
    return __float2bfloat16_rn(widened(element));
}

template <typename Element>
__device__ std::uint32_t staged_key_pair_word(const StagedHeadRows<Element>& rows, const std::uint32_t key, const std::uint32_t column)
{
    if constexpr (std::is_same_v<Element, __nv_bfloat16>) {
        return adjacent_elements_word(&rows[key][column]);
    } else {
        return paired_elements_word(bf16_without_kv_scale_of(rows[key][column]), bf16_without_kv_scale_of(rows[key][column + 1]));
    }
}

template <typename Element>
__device__ std::uint32_t staged_value_pair_word(
    const StagedHeadRows<Element>& rows,
    const std::uint32_t first_key,
    const std::uint32_t column)
{
    return paired_elements_word(bf16_without_kv_scale_of(rows[first_key][column]), bf16_without_kv_scale_of(rows[first_key + 1][column]));
}

__device__ inline std::uint32_t token_of_block_row(const AttentionBlockRows rows, const std::uint32_t block_row)
{
    return rows.tile_first_token + ((rows.first_row_in_tile + block_row) / rows.query_heads_per_key_value_head);
}

__device__ inline std::uint64_t query_tensor_row_of(
    const AttentionBlockRows rows,
    const std::uint32_t block_row,
    const QueryHeadCount query_head_count)
{
    const std::uint32_t head_in_group = (rows.first_row_in_tile + block_row) % rows.query_heads_per_key_value_head;

    return (static_cast<std::uint64_t>(token_of_block_row(rows, block_row)) * query_head_count.value) +
           (static_cast<std::uint64_t>(rows.key_value_head) * rows.query_heads_per_key_value_head) + head_in_group;
}

__device__ inline AttentionQueryTile validated_query_tile(
    const AttentionQueryTile* const query_tiles,
    const std::uint32_t tile_index,
    const TokenCount token_count)
{
    const AttentionQueryTile tile = query_tiles[tile_index];

    if (tile.token_count == 0 || tile.token_count > attention_query_tile_max_tokens ||
        tile.first_token > token_count.value || tile.token_count > token_count.value - tile.first_token) {
        __trap();
    }

    return tile;
}

__device__ inline std::uint32_t last_block_row_position(
    const AttentionBlockRows rows,
    const TokenPositions<const std::uint32_t> token_positions)
{
    std::uint32_t last_position = 0;

    for (std::uint32_t block_row = 0; block_row < rows.row_count; ++block_row) {
        last_position = max(last_position, token_positions.elements[token_of_block_row(rows, block_row)]);
    }

    return last_position;
}

__device__ inline AttentionLaneRows lane_rows_of(
    const AttentionBlockRows rows,
    const TokenPositions<const std::uint32_t> token_positions,
    const QueryHeadCount query_head_count,
    const std::uint32_t last_position)
{
    AttentionLaneRows lane_rows {};

#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        const std::uint32_t block_row = quad_of_lane() + (lane_row * attention_lane_row_stride);

        lane_rows.in_block[lane_row] = block_row < rows.row_count;
        lane_rows.positions[lane_row] =
            lane_rows.in_block[lane_row] ? token_positions.elements[token_of_block_row(rows, block_row)] : last_position;
        lane_rows.query_tensor_rows[lane_row] =
            lane_rows.in_block[lane_row] ? query_tensor_row_of(rows, block_row, query_head_count) : 0;

        if (lane_rows.positions[lane_row] / attention_key_tile_keys != last_position / attention_key_tile_keys) {
            __trap();
        }
    }

    return lane_rows;
}

__device__ inline void ensure_tile_tokens_share_page_table_offset(
    const AttentionQueryTile tile,
    const TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets)
{
    for (std::uint32_t token = tile.first_token + 1; token < tile.first_token + tile.token_count; ++token) {
        if (token_page_table_offsets.elements[token] != token_page_table_offsets.elements[tile.first_token]) {
            __trap();
        }
    }
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void stage_block_queries(
    AttendHeadsStaging<Element, RowBlocks>& staging,
    const Queries<const __nv_bfloat16> queries,
    const AttentionBlockRows rows,
    const QueryHeadCount query_head_count,
    const HeadColumnCount head_column_count)
{
    constexpr std::uint32_t elements_per_vector = elements_per_vector_copy<__nv_bfloat16>;
    const std::uint32_t vectors_per_row = head_column_count.value / elements_per_vector;

    for (std::uint32_t vector = threadIdx.x % attention_threads; vector < attention_mma_rows * vectors_per_row; vector += attention_threads) {
        const std::uint32_t block_row = vector / vectors_per_row;
        const std::uint32_t first_column = (vector % vectors_per_row) * elements_per_vector;
        const bool in_block = block_row < rows.row_count;

        __pipeline_memcpy_async(
            &staging.queries[row_block_of_warp<RowBlocks>()][block_row][first_column],
            in_block ? &queries.elements[(query_tensor_row_of(rows, block_row, query_head_count) * head_column_count.value) + first_column]
                     : queries.elements,
            sizeof(uint4),
            in_block ? 0 : sizeof(uint4));
    }
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void stage_cell_element_offsets(
    AttendHeadsStaging<Element, RowBlocks>& staging,
    const KeyValueHeadCellAddressing cells,
    const KeyTile key_tile)
{
    if (threadIdx.x < key_tile.staged_key_count) {
        staging.cell_element_offsets[threadIdx.x] =
            kv_cell_first_element(
                cells.page_table,
                cells.page_table_entry_count,
                cells.page_table_offset,
                key_tile.first_position + threadIdx.x,
                cells.tokens_per_page,
                cells.kv_page_count,
                cells.elements_per_kv_page,
                cells.cell_element_count) +
            cells.head_first_element;
    }
}

template <std::uint32_t RowBlocks, typename Element>
__device__ void stage_tile_cell_rows(
    StagedHeadRows<Element>& staged_rows,
    const Element* const cells,
    const std::uint64_t (&cell_element_offsets)[attention_key_tile_keys],
    const KeyTile key_tile,
    const HeadColumnCount head_column_count)
{
    constexpr std::uint32_t elements_per_vector = elements_per_vector_copy<Element>;
    const std::uint32_t vectors_per_row = head_column_count.value / elements_per_vector;

    for (std::uint32_t vector = threadIdx.x; vector < attention_key_tile_keys * vectors_per_row; vector += RowBlocks * attention_threads) {
        const std::uint32_t key = vector / vectors_per_row;
        const std::uint32_t first_column = (vector % vectors_per_row) * elements_per_vector;
        const bool staged = key < key_tile.staged_key_count;

        __pipeline_memcpy_async(
            &staged_rows[key][first_column],
            staged ? &cells[cell_element_offsets[key] + first_column] : cells,
            sizeof(uint4),
            staged ? 0 : sizeof(uint4));
    }

    __pipeline_commit();
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void score_warp_keys(
    AttentionAccumulators (&scores)[attention_score_column_tiles_per_warp],
    const AttendHeadsStaging<Element, RowBlocks>& staging,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t quad = quad_of_lane();
    const std::uint32_t column_in_quad = lane_in_quad() * attention_elements_per_operand_word;

#pragma unroll
    for (AttentionAccumulators& column_tile_scores : scores) {
#pragma unroll
        for (float& score : column_tile_scores) {
            score = 0.0F;
        }
    }

    for (std::uint32_t k_step = 0; k_step < head_column_count.value / attention_mma_k; ++k_step) {
        const std::uint32_t lower_column = (k_step * attention_mma_k) + column_in_quad;
        const std::uint32_t upper_column = lower_column + attention_mma_half_k;
        const std::uint32_t lower_row_lower_k = adjacent_elements_word(&staging.queries[row_block_of_warp<RowBlocks>()][quad][lower_column]);
        const std::uint32_t upper_row_lower_k = adjacent_elements_word(&staging.queries[row_block_of_warp<RowBlocks>()][quad + attention_lane_row_stride][lower_column]);
        const std::uint32_t lower_row_upper_k = adjacent_elements_word(&staging.queries[row_block_of_warp<RowBlocks>()][quad][upper_column]);
        const std::uint32_t upper_row_upper_k = adjacent_elements_word(&staging.queries[row_block_of_warp<RowBlocks>()][quad + attention_lane_row_stride][upper_column]);

#pragma unroll
        for (std::uint32_t column_tile = 0; column_tile < attention_score_column_tiles_per_warp; ++column_tile) {
            const std::uint32_t key = (warp_in_row_block() * attention_keys_per_warp) + (column_tile * attention_mma_columns) + quad;
            AttentionAccumulators& tile_scores = scores[column_tile];

            AttentionMmaInstruction::fma(
                tile_scores[0],
                tile_scores[1],
                tile_scores[2],
                tile_scores[3],
                lower_row_lower_k,
                upper_row_lower_k,
                lower_row_upper_k,
                upper_row_upper_k,
                staged_key_pair_word(staging.key_rows, key, lower_column),
                staged_key_pair_word(staging.key_rows, key, upper_column),
                tile_scores[0],
                tile_scores[1],
                tile_scores[2],
                tile_scores[3]);
        }
    }
}

__device__ inline std::uint32_t warp_key_of_accumulator(const std::uint32_t column_tile, const std::uint32_t accumulator)
{
    return (warp_in_row_block() * attention_keys_per_warp) + (column_tile * attention_mma_columns) +
           (lane_in_quad() * attention_elements_per_operand_word) + (accumulator % attention_elements_per_operand_word);
}

__device__ inline void scale_and_mask_warp_scores(
    AttentionAccumulators (&scores)[attention_score_column_tiles_per_warp],
    const AttentionLaneRows& lane_rows,
    const KeyTile key_tile,
    const float score_scale)
{
#pragma unroll
    for (std::uint32_t column_tile = 0; column_tile < attention_score_column_tiles_per_warp; ++column_tile) {
#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < attention_mma_accumulators_per_lane; ++accumulator) {
            const std::uint32_t key_position = key_tile.first_position + warp_key_of_accumulator(column_tile, accumulator);
            const std::uint32_t lane_row = accumulator / attention_elements_per_operand_word;

            scores[column_tile][accumulator] = key_position <= lane_rows.positions[lane_row]
                ? __fmul_rn(scores[column_tile][accumulator], score_scale)
                : -cuda::std::numeric_limits<float>::infinity();
        }
    }
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void stage_warp_row_score_maxima(
    AttendHeadsStaging<Element, RowBlocks>& staging,
    const AttentionAccumulators (&scores)[attention_score_column_tiles_per_warp])
{
#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        const std::uint32_t first_accumulator = lane_row * attention_elements_per_operand_word;
        float maximum = -cuda::std::numeric_limits<float>::infinity();

#pragma unroll
        for (const AttentionAccumulators& column_tile_scores : scores) {
            maximum = fmaxf(maximum, column_tile_scores[first_accumulator]);
            maximum = fmaxf(maximum, column_tile_scores[first_accumulator + 1]);
        }

        for (std::uint32_t lane_offset = 1; lane_offset < attention_lanes_per_quad; lane_offset *= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(full_warp_mask, maximum, static_cast<int>(lane_offset)));
        }

        if (lane_in_quad() == 0) {
            staging.warp_row_score_maxima[row_block_of_warp<RowBlocks>()][warp_in_row_block()][quad_of_lane() + (lane_row * attention_lane_row_stride)] = maximum;
        }
    }
}

__device__ inline void rescale_row_states_to_new_maxima(
    AttentionRowStates& states,
    const float (&corrections)[attention_rows_per_lane],
    const std::uint32_t value_column_tile_count)
{
#pragma unroll
    for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
        if (column_tile < value_column_tile_count) {
#pragma unroll
            for (std::uint32_t accumulator = 0; accumulator < attention_mma_accumulators_per_lane; ++accumulator) {
                states.weighted_values[column_tile][accumulator] = __fmul_rn(
                    states.weighted_values[column_tile][accumulator], corrections[accumulator / attention_elements_per_operand_word]);
            }
        }
    }

#pragma unroll
    for (std::uint32_t accumulator = 0; accumulator < attention_mma_accumulators_per_lane; ++accumulator) {
        states.weight_sums[accumulator] =
            __fmul_rn(states.weight_sums[accumulator], corrections[accumulator / attention_elements_per_operand_word]);
    }
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void weigh_warp_keys(
    AttendHeadsStaging<Element, RowBlocks>& staging,
    AttentionRowStates& states,
    const AttentionAccumulators (&scores)[attention_score_column_tiles_per_warp],
    const KeyTile key_tile,
    const std::uint32_t value_column_tile_count)
{
    float corrections[attention_rows_per_lane];

#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        const std::uint32_t block_row = quad_of_lane() + (lane_row * attention_lane_row_stride);
        float tile_maximum = staging.warp_row_score_maxima[row_block_of_warp<RowBlocks>()][0][block_row];

#pragma unroll
        for (std::uint32_t warp = 1; warp < attention_warps; ++warp) {
            tile_maximum = fmaxf(tile_maximum, staging.warp_row_score_maxima[row_block_of_warp<RowBlocks>()][warp][block_row]);
        }

        const float new_maximum = starts_key_split(key_tile) ? tile_maximum : fmaxf(states.score_maxima[lane_row], tile_maximum);

        corrections[lane_row] =
            starts_key_split(key_tile) ? 1.0F : expf(__fsub_rn(states.score_maxima[lane_row], new_maximum));
        states.score_maxima[lane_row] = new_maximum;
    }

#pragma unroll
    for (std::uint32_t column_tile = 0; column_tile < attention_score_column_tiles_per_warp; ++column_tile) {
#pragma unroll
        for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
            const std::uint32_t first_accumulator = lane_row * attention_elements_per_operand_word;
            const std::uint32_t weights = paired_elements_word(
                __float2bfloat16_rn(expf(__fsub_rn(scores[column_tile][first_accumulator], states.score_maxima[lane_row]))),
                __float2bfloat16_rn(expf(__fsub_rn(scores[column_tile][first_accumulator + 1], states.score_maxima[lane_row]))));

            std::memcpy(
                &staging.score_exponentials[row_block_of_warp<RowBlocks>()][quad_of_lane() + (lane_row * attention_lane_row_stride)]
                                    [warp_key_of_accumulator(column_tile, first_accumulator)],
                &weights,
                sizeof(weights));
        }
    }

    if (!starts_key_split(key_tile)) {
        rescale_row_states_to_new_maxima(states, corrections, value_column_tile_count);
    }
}

template <typename Element, std::uint32_t RowBlocks>
__device__ void accumulate_weighted_values(
    AttentionRowStates& states,
    const AttendHeadsStaging<Element, RowBlocks>& staging,
    const std::uint32_t value_column_tile_count)
{
    const std::uint32_t quad = quad_of_lane();
    const std::uint32_t key_in_quad = lane_in_quad() * attention_elements_per_operand_word;
    const std::uint32_t first_warp_column = warp_in_row_block() * value_column_tile_count * attention_mma_columns;
    const std::uint32_t pair_of_ones = paired_elements_word(__float2bfloat16_rn(1.0F), __float2bfloat16_rn(1.0F));

#pragma unroll
    for (std::uint32_t k_step = 0; k_step < attention_value_mma_k_steps; ++k_step) {
        const std::uint32_t lower_key = (k_step * attention_mma_k) + key_in_quad;
        const std::uint32_t upper_key = lower_key + attention_mma_half_k;
        const std::uint32_t lower_row_lower_k = adjacent_elements_word(&staging.score_exponentials[row_block_of_warp<RowBlocks>()][quad][lower_key]);
        const std::uint32_t upper_row_lower_k = adjacent_elements_word(&staging.score_exponentials[row_block_of_warp<RowBlocks>()][quad + attention_lane_row_stride][lower_key]);
        const std::uint32_t lower_row_upper_k = adjacent_elements_word(&staging.score_exponentials[row_block_of_warp<RowBlocks>()][quad][upper_key]);
        const std::uint32_t upper_row_upper_k = adjacent_elements_word(&staging.score_exponentials[row_block_of_warp<RowBlocks>()][quad + attention_lane_row_stride][upper_key]);

#pragma unroll
        for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
            if (column_tile < value_column_tile_count) {
                const std::uint32_t column = first_warp_column + (column_tile * attention_mma_columns) + quad;
                AttentionAccumulators& weighted_values = states.weighted_values[column_tile];

                AttentionMmaInstruction::fma(
                    weighted_values[0],
                    weighted_values[1],
                    weighted_values[2],
                    weighted_values[3],
                    lower_row_lower_k,
                    upper_row_lower_k,
                    lower_row_upper_k,
                    upper_row_upper_k,
                    staged_value_pair_word(staging.value_rows, lower_key, column),
                    staged_value_pair_word(staging.value_rows, upper_key, column),
                    weighted_values[0],
                    weighted_values[1],
                    weighted_values[2],
                    weighted_values[3]);
            }
        }

        AttentionMmaInstruction::fma(
            states.weight_sums[0],
            states.weight_sums[1],
            states.weight_sums[2],
            states.weight_sums[3],
            lower_row_lower_k,
            upper_row_lower_k,
            lower_row_upper_k,
            upper_row_upper_k,
            pair_of_ones,
            pair_of_ones,
            states.weight_sums[0],
            states.weight_sums[1],
            states.weight_sums[2],
            states.weight_sums[3]);
    }
}

template <typename KvCache>
__device__ void store_normalized_outputs(
    const AttentionRowStates& states,
    const AttentionLaneRows& lane_rows,
    const KvCache cache,
    __nv_bfloat16* const outputs,
    const std::uint32_t value_column_tile_count,
    const HeadColumnCount head_column_count)
{
    const std::uint32_t first_warp_column = warp_in_row_block() * value_column_tile_count * attention_mma_columns;

#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        if (lane_rows.in_block[lane_row]) {
            const std::uint32_t first_accumulator = lane_row * attention_elements_per_operand_word;
            const float weight_sum = states.weight_sums[first_accumulator];

#pragma unroll
            for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
                if (column_tile < value_column_tile_count) {
                    const std::uint32_t column = first_warp_column + (column_tile * attention_mma_columns) +
                                                 (lane_in_quad() * attention_elements_per_operand_word);
                    const std::uint32_t pair = paired_elements_word(
                        __float2bfloat16_rn(
                            scaled_by_value_scale(cache, __fdiv_rn(states.weighted_values[column_tile][first_accumulator], weight_sum))),
                        __float2bfloat16_rn(scaled_by_value_scale(
                            cache, __fdiv_rn(states.weighted_values[column_tile][first_accumulator + 1], weight_sum))));

                    std::memcpy(&outputs[(lane_rows.query_tensor_rows[lane_row] * head_column_count.value) + column], &pair, sizeof(pair));
                }
            }
        }
    }
}

template <typename KvCache>
struct AttendedKeyValueHead {
    KeyCells<const typename KvCache::Element> key_cells;
    ValueCells<const typename KvCache::Element> value_cells;
    KvCache cache;
    KeyValueHeadCellAddressing cell_addressing;
    float score_scale;
    std::uint32_t value_column_tile_count;
    HeadColumnCount head_column_count;
};

struct AttentionKeySplitPartials {
    KeySplitPartialWeightedValues<float> weighted_values;
    KeySplitPartialScoreMaxima<float> score_maxima;
    KeySplitPartialWeightSums<float> weight_sums;
    KeySplitFoldCounters<std::uint32_t> fold_counters;
    TokenKeySplitOffsets<const std::uint32_t> token_key_split_offsets;
    KeySplitThreadBlocksPerToken key_split_thread_blocks_per_token;
};

struct BlockKeySplit {
    std::uint32_t last_position;
    std::uint32_t key_split;
    std::uint64_t fold_counter_index;
};

struct KeyTileRange {
    std::uint32_t first_position;
    std::uint32_t last_position;
};

__device__ inline void fold_key_split(
    AttentionRowStates& merged,
    const AttentionRowStates& split,
    const std::uint32_t value_column_tile_count)
{
    float merged_factors[attention_rows_per_lane];
    float split_factors[attention_rows_per_lane];

#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        const float folded_maximum = fmaxf(merged.score_maxima[lane_row], split.score_maxima[lane_row]);

        merged_factors[lane_row] = expf(__fsub_rn(merged.score_maxima[lane_row], folded_maximum));
        split_factors[lane_row] = expf(__fsub_rn(split.score_maxima[lane_row], folded_maximum));
        merged.score_maxima[lane_row] = folded_maximum;
    }

#pragma unroll
    for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
        if (column_tile < value_column_tile_count) {
#pragma unroll
            for (std::uint32_t accumulator = 0; accumulator < attention_mma_accumulators_per_lane; ++accumulator) {
                const std::uint32_t lane_row = accumulator / attention_elements_per_operand_word;

                merged.weighted_values[column_tile][accumulator] = __fmaf_rn(
                    merged.weighted_values[column_tile][accumulator],
                    merged_factors[lane_row],
                    __fmul_rn(split.weighted_values[column_tile][accumulator], split_factors[lane_row]));
            }
        }
    }

#pragma unroll
    for (std::uint32_t accumulator = 0; accumulator < attention_mma_accumulators_per_lane; ++accumulator) {
        const std::uint32_t lane_row = accumulator / attention_elements_per_operand_word;

        merged.weight_sums[accumulator] = __fmaf_rn(
            merged.weight_sums[accumulator], merged_factors[lane_row], __fmul_rn(split.weight_sums[accumulator], split_factors[lane_row]));
    }
}

__device__ inline std::uint32_t warp_value_column(const std::uint32_t value_column_tile_count, const std::uint32_t column_tile)
{
    return (warp_in_row_block() * value_column_tile_count * attention_mma_columns) + (column_tile * attention_mma_columns) +
           (lane_in_quad() * attention_elements_per_operand_word);
}

__device__ inline std::uint64_t key_split_record_of(
    const AttentionKeySplitPartials partials,
    const std::uint64_t query_tensor_row,
    const QueryHeadCount query_head_count,
    const std::uint32_t key_split)
{
    const std::uint64_t token = query_tensor_row / query_head_count.value;

    return ((partials.token_key_split_offsets.elements[token] + key_split) * static_cast<std::uint64_t>(query_head_count.value)) +
           (query_tensor_row % query_head_count.value);
}

__device__ inline void store_key_split_partial(
    const AttentionRowStates& states,
    const AttentionLaneRows& lane_rows,
    const AttentionKeySplitPartials partials,
    const std::uint32_t key_split,
    const QueryHeadCount query_head_count,
    const std::uint32_t value_column_tile_count,
    const HeadColumnCount head_column_count)
{
#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        if (lane_rows.in_block[lane_row]) {
            const std::uint64_t record = key_split_record_of(partials, lane_rows.query_tensor_rows[lane_row], query_head_count, key_split);
            const std::uint32_t first_accumulator = lane_row * attention_elements_per_operand_word;

            if (warp_in_row_block() == 0 && lane_in_quad() == 0) {
                partials.score_maxima.elements[record] = states.score_maxima[lane_row];
                partials.weight_sums.elements[record] = states.weight_sums[first_accumulator];
            }

#pragma unroll
            for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
                if (column_tile < value_column_tile_count) {
                    const std::uint64_t element = (record * head_column_count.value) + warp_value_column(value_column_tile_count, column_tile);

                    partials.weighted_values.elements[element] = states.weighted_values[column_tile][first_accumulator];
                    partials.weighted_values.elements[element + 1] = states.weighted_values[column_tile][first_accumulator + 1];
                }
            }
        }
    }
}

__device__ inline AttentionRowStates loaded_key_split_partial(
    const AttentionLaneRows& lane_rows,
    const AttentionKeySplitPartials partials,
    const std::uint32_t key_split,
    const QueryHeadCount query_head_count,
    const std::uint32_t value_column_tile_count,
    const HeadColumnCount head_column_count)
{
    AttentionRowStates states {};

#pragma unroll
    for (std::uint32_t lane_row = 0; lane_row < attention_rows_per_lane; ++lane_row) {
        if (lane_rows.in_block[lane_row]) {
            const std::uint64_t record = key_split_record_of(partials, lane_rows.query_tensor_rows[lane_row], query_head_count, key_split);
            const std::uint32_t first_accumulator = lane_row * attention_elements_per_operand_word;
            const float weight_sum = __ldcg(&partials.weight_sums.elements[record]);

            states.score_maxima[lane_row] = __ldcg(&partials.score_maxima.elements[record]);
            states.weight_sums[first_accumulator] = weight_sum;
            states.weight_sums[first_accumulator + 1] = weight_sum;

#pragma unroll
            for (std::uint32_t column_tile = 0; column_tile < attention_max_value_column_tiles_per_warp; ++column_tile) {
                if (column_tile < value_column_tile_count) {
                    const std::uint64_t element = (record * head_column_count.value) + warp_value_column(value_column_tile_count, column_tile);

                    states.weighted_values[column_tile][first_accumulator] = __ldcg(&partials.weighted_values.elements[element]);
                    states.weighted_values[column_tile][first_accumulator + 1] = __ldcg(&partials.weighted_values.elements[element + 1]);
                }
            }
        }
    }

    return states;
}

template <typename KvCache, std::uint32_t RowBlocks>
__device__ void attend_key_tiles(
    AttendHeadsStaging<typename KvCache::Element, RowBlocks>& staging,
    AttentionRowStates& merged_states,
    const AttentionLaneRows& lane_rows,
    const AttendedKeyValueHead<KvCache> head,
    const KeyTileRange range)
{
    AttentionRowStates split_states {};

    stage_tile_cell_rows<RowBlocks>(
        staging.key_rows, head.key_cells.elements, staging.cell_element_offsets, key_tile_at(range.first_position, range.last_position), head.head_column_count);
    stage_tile_cell_rows<RowBlocks>(
        staging.value_rows, head.value_cells.elements, staging.cell_element_offsets, key_tile_at(range.first_position, range.last_position), head.head_column_count);

    for (std::uint32_t first_position = range.first_position; first_position <= range.last_position; first_position += attention_key_tile_keys) {
        const KeyTile key_tile = key_tile_at(first_position, range.last_position);
        const bool next_key_tile_exists = range.last_position - first_position >= attention_key_tile_keys;
        AttentionAccumulators scores[attention_score_column_tiles_per_warp];

        __pipeline_wait_prior(1);
        __syncthreads();
        score_warp_keys(scores, staging, head.head_column_count);
        scale_and_mask_warp_scores(scores, lane_rows, key_tile, head.score_scale);
        stage_warp_row_score_maxima(staging, scores);
        __syncthreads();
        weigh_warp_keys(staging, split_states, scores, key_tile, head.value_column_tile_count);

        if (next_key_tile_exists) {
            stage_cell_element_offsets(staging, head.cell_addressing, key_tile_at(first_position + attention_key_tile_keys, range.last_position));
        }

        __syncthreads();

        if (next_key_tile_exists) {
            stage_tile_cell_rows<RowBlocks>(
                staging.key_rows,
                head.key_cells.elements,
                staging.cell_element_offsets,
                key_tile_at(first_position + attention_key_tile_keys, range.last_position),
                head.head_column_count);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }

        __syncthreads();
        accumulate_weighted_values(split_states, staging, head.value_column_tile_count);
        __syncthreads();

        if (!next_key_tile_exists || (first_position + attention_key_tile_keys) % attention_key_split_keys == 0) {
            if (first_position / attention_key_split_keys == range.first_position / attention_key_split_keys) {
                merged_states = split_states;
            } else {
                fold_key_split(merged_states, split_states, head.value_column_tile_count);
            }

            split_states = AttentionRowStates {};
        }

        if (next_key_tile_exists) {
            stage_tile_cell_rows<RowBlocks>(
                staging.value_rows,
                head.value_cells.elements,
                staging.cell_element_offsets,
                key_tile_at(first_position + attention_key_tile_keys, range.last_position),
                head.head_column_count);
        }
    }
}

template <typename KvCache, std::uint32_t RowBlocks>
__device__ void fold_key_splits_across_blocks(
    AttendHeadsStaging<typename KvCache::Element, RowBlocks>& staging,
    AttentionRowStates& split_states,
    const AttentionLaneRows& lane_rows,
    const AttendedKeyValueHead<KvCache> head,
    const AttentionKeySplitPartials partials,
    const BlockKeySplit block_key_split,
    const QueryHeadCount query_head_count)
{
    const std::uint32_t token_key_split_count = (block_key_split.last_position / attention_key_split_keys) + 1;

    store_key_split_partial(
        split_states, lane_rows, partials, block_key_split.key_split, query_head_count, head.value_column_tile_count, head.head_column_count);
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) {
        std::uint32_t& fold_counter = partials.fold_counters.elements[block_key_split.fold_counter_index];

        staging.folds_key_split_partials = atomicAdd(&fold_counter, 1U) == token_key_split_count - 1;

        if (staging.folds_key_split_partials) {
            fold_counter = 0;
        }
    }

    __syncthreads();

    if (staging.folds_key_split_partials) {
        __threadfence();

        split_states =
            loaded_key_split_partial(lane_rows, partials, 0, query_head_count, head.value_column_tile_count, head.head_column_count);

        for (std::uint32_t folded_split = 1; folded_split < token_key_split_count; ++folded_split) {
            fold_key_split(
                split_states,
                loaded_key_split_partial(
                    lane_rows, partials, folded_split, query_head_count, head.value_column_tile_count, head.head_column_count),
                head.value_column_tile_count);
        }
    }
}

template <typename KvCache, std::uint32_t RowBlocks>
__device__ void attend_heads_of(
    AttendHeadsStaging<typename KvCache::Element, RowBlocks>& staging,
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
    const AttentionKeySplitPartials partials,
    __nv_bfloat16* const output)
{
    const std::uint32_t tile_index = blockIdx.x / partials.key_split_thread_blocks_per_token.value;
    const std::uint32_t key_split = blockIdx.x % partials.key_split_thread_blocks_per_token.value;
    const bool splits_keys_across_blocks = partials.key_split_thread_blocks_per_token.value > 1;
    const AttentionQueryTile tile = validated_query_tile(query_tiles, tile_index, token_count);
    const std::uint32_t query_heads_per_key_value_head = query_head_count.value / key_value_head_count.value;
    const std::uint32_t key_value_head = blockIdx.y % key_value_head_count.value;
    const std::uint32_t first_row_of_thread_block_in_tile = (blockIdx.y / key_value_head_count.value) * RowBlocks * attention_mma_rows;
    const std::uint32_t first_row_of_row_block_in_tile = first_row_of_thread_block_in_tile + (row_block_of_warp<RowBlocks>() * attention_mma_rows);
    const std::uint32_t tile_row_count = tile.token_count * query_heads_per_key_value_head;

    if (first_row_of_thread_block_in_tile >= tile_row_count) {
        return;
    }

    if (splits_keys_across_blocks && tile.token_count != 1) {
        __trap();
    }

    ensure_tile_tokens_share_page_table_offset(tile, token_page_table_offsets);

    const AttentionBlockRows rows {
        tile.first_token,
        first_row_of_row_block_in_tile,
        first_row_of_row_block_in_tile < tile_row_count ? min(attention_mma_rows, tile_row_count - first_row_of_row_block_in_tile) : 0,
        query_heads_per_key_value_head,
        key_value_head,
    };
    const std::uint32_t last_position = last_block_row_position(
        AttentionBlockRows {
            tile.first_token,
            first_row_of_thread_block_in_tile,
            min(RowBlocks * attention_mma_rows, tile_row_count - first_row_of_thread_block_in_tile),
            query_heads_per_key_value_head,
            key_value_head,
        },
        token_positions);

    if (splits_keys_across_blocks && key_split > last_position / attention_key_split_keys) {
        return;
    }

    const AttentionLaneRows lane_rows = lane_rows_of(rows, token_positions, query_head_count, last_position);
    const AttendedKeyValueHead<KvCache> head {
        key_cells,
        value_cells,
        cache,
        KeyValueHeadCellAddressing {
            page_table,
            page_table_entry_count,
            PageTableOffset {token_page_table_offsets.elements[tile.first_token]},
            tokens_per_page,
            kv_page_count,
            elements_per_kv_page,
            CellElementCount {key_value_head_count.value * head_column_count.value},
            static_cast<std::uint64_t>(key_value_head) * head_column_count.value,
        },
        attention_score_scale(cache, scale.value),
        head_column_count.value / attention_warps / attention_mma_columns,
        head_column_count,
    };
    const std::uint32_t first_position = splits_keys_across_blocks ? key_split * attention_key_split_keys : 0;
    const KeyTileRange range {
        first_position,
        splits_keys_across_blocks ? min(first_position + attention_key_split_keys - 1, last_position) : last_position,
    };
    AttentionRowStates merged_states {};

    stage_block_queries(staging, queries, rows, query_head_count, head_column_count);
    stage_cell_element_offsets(staging, head.cell_addressing, key_tile_at(range.first_position, range.last_position));
    __syncthreads();
    attend_key_tiles(staging, merged_states, lane_rows, head, range);

    if (splits_keys_across_blocks) {
        const std::uint32_t row_blocks_per_token = (query_heads_per_key_value_head + attention_mma_rows - 1) / attention_mma_rows;

        fold_key_splits_across_blocks(
            staging,
            merged_states,
            lane_rows,
            head,
            partials,
            BlockKeySplit {
                last_position,
                key_split,
                (static_cast<std::uint64_t>(tile_index) * key_value_head_count.value * row_blocks_per_token) + blockIdx.y,
            },
            query_head_count);
    }

    if (!splits_keys_across_blocks || staging.folds_key_split_partials) {
        store_normalized_outputs(merged_states, lane_rows, cache, output, head.value_column_tile_count, head_column_count);
    }
}

}

#endif
