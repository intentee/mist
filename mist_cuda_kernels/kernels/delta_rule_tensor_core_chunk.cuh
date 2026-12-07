#ifndef MIST_DELTA_RULE_TENSOR_CORE_CHUNK_CUH
#define MIST_DELTA_RULE_TENSOR_CORE_CHUNK_CUH

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/numeric/int.hpp>
#include <cute/pointer.hpp>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "delta_rule_chunks.cuh"
#include "reductions.cuh"

namespace mist::delta_rule_tensor_cores {

constexpr std::uint32_t tile_columns = MIST_DELTA_RULE_TILE_COLUMNS;
/// The M of `SM80_16x8x16_F32BF16BF16F32_TN`: the state columns of one accumulator fragment (vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp`).
constexpr std::uint32_t mma_m = 16;
/// The N of `SM80_16x8x16_F32BF16BF16F32_TN`: the chunk rows or state keys of one accumulator fragment (vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp`).
constexpr std::uint32_t mma_n = 8;
/// The K of `SM80_16x8x16_F32BF16BF16F32_TN`: the chunk rows or state keys one instruction sums over.
constexpr std::uint32_t mma_k = 16;
constexpr std::uint32_t chunk_rows = tokens_per_delta_rule_chunk;
constexpr std::uint32_t row_fragments = chunk_rows / mma_n;
constexpr std::uint32_t max_key_dimension = MIST_DELTA_RULE_MAX_KEY_DIMENSION;
constexpr std::uint32_t warps_per_tile = MIST_DELTA_RULE_WARPS_PER_TILE;
constexpr std::uint32_t keys_per_warp = max_key_dimension / warps_per_tile;
constexpr std::uint32_t key_fragments_per_warp = keys_per_warp / mma_n;
constexpr std::uint32_t k_steps_per_warp = keys_per_warp / mma_k;
constexpr std::uint32_t bf16_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);
/// Rows of one `ldmatrix` matrix (`SM75_U32x4_LDSM_N`, vendored CUTLASS v4.8.1 `cute/arch/copy_sm75.hpp`).
constexpr std::uint32_t ldmatrix_rows = 8;
/// One 16-byte vector past each staged row, so the eight rows an `ldmatrix` matrix reads start in different banks (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory": 32 banks of 4 bytes).
constexpr std::uint32_t staged_key_dimension_row_bf16 = max_key_dimension + bf16_per_vector;
/// Eight floats past each staged row of chunk coefficients, so the 16 lanes of a half warp reading two floats each of four rows hit 32 different banks (same guide and section).
constexpr std::uint32_t staged_coefficient_row_floats = chunk_rows + 8;

static_assert(tile_columns == mma_m);
static_assert(chunk_rows == mma_k);
static_assert(row_fragments == 2);
static_assert(max_key_dimension % (warps_per_tile * mma_k) == 0);
static_assert(key_fragments_per_warp % 2 == 0);
static_assert(warps_per_tile >= row_fragments);

using Accumulator = float[4];
using RowFragments = Accumulator[row_fragments];
using StagedKeyDimensionRow = __nv_bfloat16[staged_key_dimension_row_bf16];
using StagedCoefficientRow = float[staged_coefficient_row_floats];

/// Two floats split into BF16 parts: the pair of their roundings and the pair of what the roundings left.
struct SplitBf16Pairs {
    std::uint32_t high;
    std::uint32_t low;
};

struct SplitAFragment {
    std::uint32_t high[4];
    std::uint32_t low[4];
};

struct FragmentLane {
    std::uint32_t group;
    std::uint32_t thread_in_group;
};

struct ChunkProjections {
    RowFragments onto_keys;
    RowFragments onto_queries;
};

/// Lanes of one group of `SM80_16x8x16_F32BF16BF16F32_TN`'s fragment layouts: lane = 4 × group + thread in group (PTX ISA 9.2, "Matrix Fragments for mma.m16n8k16").
constexpr std::uint32_t lanes_per_group = 4;
constexpr std::uint32_t groups_per_warp = threads_per_warp / lanes_per_group;

__device__ inline FragmentLane fragment_lane()
{
    return FragmentLane {(threadIdx.x / lanes_per_group) % groups_per_warp, threadIdx.x % lanes_per_group};
}

/// The chunk row of a lane's accumulator element, its N index: 2t and 2t + 1 of the row fragment.
__device__ inline std::uint32_t accumulator_chunk_row(const FragmentLane lane, const std::uint32_t row_fragment, const std::uint32_t element)
{
    return (row_fragment * mma_n) + (2 * lane.thread_in_group) + (element % 2);
}

/// The state column of a lane's accumulator element, its M index: g and g + 8.
__device__ inline std::uint32_t accumulator_state_column(const FragmentLane lane, const std::uint32_t element)
{
    return lane.group + ((mma_m / 2) * (element / 2));
}

__device__ inline SplitBf16Pairs split_bf16_pairs(const float even, const float odd)
{
    const std::uint32_t high = mist::packed_bf16_pair(even, odd);

    return SplitBf16Pairs {high, mist::packed_bf16_pair(__fsub_rn(even, mist::even_bf16_of_pair(high)), __fsub_rn(odd, mist::odd_bf16_of_pair(high)))};
}

__device__ inline SplitAFragment split_a_fragment(const Accumulator& first_k_half, const Accumulator& second_k_half)
{
    const SplitBf16Pairs operands[4] = {
        split_bf16_pairs(first_k_half[0], first_k_half[1]),
        split_bf16_pairs(first_k_half[2], first_k_half[3]),
        split_bf16_pairs(second_k_half[0], second_k_half[1]),
        split_bf16_pairs(second_k_half[2], second_k_half[3]),
    };
    SplitAFragment split {};

#pragma unroll
    for (std::uint32_t reg = 0; reg < 4; ++reg) {
        split.high[reg] = operands[reg].high;
        split.low[reg] = operands[reg].low;
    }

    return split;
}

/// One `mma.sync` m16n8k16 onto the accumulator: A's four registers, B's registers of the first and of the second eight K rows.
__device__ inline void accumulate(
    Accumulator& accumulator, const std::uint32_t (&a_fragment)[4], const std::uint32_t b_first_k_half, const std::uint32_t b_second_k_half)
{
    cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
        accumulator[0],
        accumulator[1],
        accumulator[2],
        accumulator[3],
        a_fragment[0],
        a_fragment[1],
        a_fragment[2],
        a_fragment[3],
        b_first_k_half,
        b_second_k_half,
        accumulator[0],
        accumulator[1],
        accumulator[2],
        accumulator[3]);
}

/// A split operand's low parts, then its high parts, chained onto the accumulator: the smaller terms first.
__device__ inline void accumulate_split_a(
    Accumulator& accumulator, const SplitAFragment& operand, const std::uint32_t b_first_k_half, const std::uint32_t b_second_k_half)
{
    accumulate(accumulator, operand.low, b_first_k_half, b_second_k_half);
    accumulate(accumulator, operand.high, b_first_k_half, b_second_k_half);
}

__device__ inline void add_accumulator(Accumulator& sum, const Accumulator& addend)
{
#pragma unroll
    for (std::uint32_t element = 0; element < 4; ++element) {
        sum[element] = __fadd_rn(sum[element], addend[element]);
    }
}

__device__ inline void zero_row_fragments(RowFragments& fragments)
{
#pragma unroll
    for (Accumulator& fragment : fragments) {
#pragma unroll
        for (float& element : fragment) {
            element = 0.0F;
        }
    }
}

__device__ inline const cute::uint128_t& staged_vector(const __nv_bfloat16* const first_element)
{
    return *cute::recast_ptr<const cute::uint128_t>(first_element);
}

/// The staged rows of a chunk that the state projects onto.
struct StagedProjectionRows {
    const StagedKeyDimensionRow* keys;
    const StagedKeyDimensionRow* queries;
};

/// Projects the warp's keys of the state onto the staged key and query rows: per row fragment one chain over the warp's K steps, each
/// adding the state's low, then its high BF16 parts.
__device__ inline void project_warp_state(
    const Accumulator (&state)[key_fragments_per_warp],
    const StagedProjectionRows rows,
    const std::uint32_t first_warp_key,
    const bool (&row_fragment_has_new_rows)[row_fragments],
    ChunkProjections& projections)
{
    const std::uint32_t lane_index = threadIdx.x % threads_per_warp;
    /// Lanes 0–15 address the 16 rows of the K step's first eight keys, lanes 16–31 those of its second eight.
    const std::uint32_t staged_row = lane_index % chunk_rows;
    const std::uint32_t staged_key_half = lane_index / chunk_rows;

    zero_row_fragments(projections.onto_keys);
    zero_row_fragments(projections.onto_queries);

#pragma unroll
    for (std::size_t step = 0; step < k_steps_per_warp; ++step) {
        const SplitAFragment state_operand = split_a_fragment(state[2 * step], state[(2 * step) + 1]);
        const std::size_t first_key = first_warp_key + (step * mma_k) + (static_cast<std::size_t>(staged_key_half) * ldmatrix_rows);
        std::uint32_t key_operands[4];
        std::uint32_t query_operands[4];

        cute::SM75_U32x4_LDSM_N::copy(
            staged_vector(&rows.keys[staged_row][first_key]), key_operands[0], key_operands[1], key_operands[2], key_operands[3]);
        cute::SM75_U32x4_LDSM_N::copy(
            staged_vector(&rows.queries[staged_row][first_key]), query_operands[0], query_operands[1], query_operands[2], query_operands[3]);

#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
            if (row_fragment_has_new_rows[row_fragment]) {
                accumulate_split_a(
                    projections.onto_keys[row_fragment], state_operand, key_operands[row_fragment], key_operands[row_fragment + row_fragments]);
                accumulate_split_a(
                    projections.onto_queries[row_fragment],
                    state_operand,
                    query_operands[row_fragment],
                    query_operands[row_fragment + row_fragments]);
            }
        }
    }
}

__device__ inline void add_chunk_projections(ChunkProjections& sum, const ChunkProjections& addend)
{
#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
        add_accumulator(sum.onto_keys[row_fragment], addend.onto_keys[row_fragment]);
        add_accumulator(sum.onto_queries[row_fragment], addend.onto_queries[row_fragment]);
    }
}

/// The four chunk coefficients a lane multiplies in one row fragment: columns 2t, 2t + 1, 8 + 2t and 9 + 2t of row 8 × fragment + g.
struct LaneRowCoefficients {
    float values[4];
};

__device__ inline LaneRowCoefficients lane_row_coefficients(const float* const row, const FragmentLane lane)
{
    const std::uint32_t first_column = 2 * lane.thread_in_group;

    return LaneRowCoefficients {{row[first_column], row[first_column + 1], row[(mma_k / 2) + first_column], row[(mma_k / 2) + first_column + 1]}};
}

/// A lane's coefficients of a staged row, zero from the chunk's row end on: a chunk stages none there.
__device__ inline LaneRowCoefficients staged_lane_row_coefficients(
    const StagedCoefficientRow (&coefficient_rows)[chunk_rows],
    const FragmentLane lane,
    const std::uint32_t row_fragment,
    const mist::DeltaRuleChunk chunk)
{
    const std::uint32_t row_index = (row_fragment * mma_n) + lane.group;

    if (row_index >= chunk.row_end) {
        return LaneRowCoefficients {};
    }

    return lane_row_coefficients(&coefficient_rows[row_index][0], lane);
}

/// Chains onto the accumulator a matrix operand split into high and low BF16 parts times one row fragment's transposed chunk coefficients,
/// split the same way: low × high, high × low, then high × high.
__device__ inline void accumulate_split_a_and_b(Accumulator& accumulator, const SplitAFragment& operand, const LaneRowCoefficients& coefficients)
{
    const SplitBf16Pairs first_k_half = split_bf16_pairs(coefficients.values[0], coefficients.values[1]);
    const SplitBf16Pairs second_k_half = split_bf16_pairs(coefficients.values[2], coefficients.values[3]);

    accumulate(accumulator, operand.low, first_k_half.high, second_k_half.high);
    accumulate(accumulator, operand.high, first_k_half.low, second_k_half.low);
    accumulate(accumulator, operand.high, first_k_half.high, second_k_half.high);
}

/// V_new = T·R: each row's delta mixes the residuals of its own and earlier rows by the chunk's residual weights.
__device__ inline void derive_deltas(
    const RowFragments& residuals,
    const LaneRowCoefficients (&residual_weights)[row_fragments],
    const bool (&row_fragment_has_rows_before_row_end)[row_fragments],
    RowFragments& deltas)
{
    const SplitAFragment operand = split_a_fragment(residuals[0], residuals[1]);

    zero_row_fragments(deltas);

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
        if (row_fragment_has_rows_before_row_end[row_fragment]) {
            accumulate_split_a_and_b(deltas[row_fragment], operand, residual_weights[row_fragment]);
        }
    }
}

/// O = Γ·SQ + (QKᵀ ⊙ D ⊙ M)·V_new for one row fragment, Γ the decays since the chunk start and D the decay ratios Γ_r/Γ_e the query coefficients carry, from its query projections already scaled by Γ.
__device__ inline void accumulate_outputs(Accumulator& outputs, const RowFragments& deltas, const LaneRowCoefficients& query_coefficients)
{
    accumulate_split_a_and_b(outputs, split_a_fragment(deltas[0], deltas[1]), query_coefficients);
}

/// S ← γS + (Γ_end V_new)ᵀK on the warp's keys, γ the whole chunk's decay and Γ_end the decays from each row to the chunk's end: each key fragment starts from its decayed state and chains the low, then the high
/// BF16 parts of the decayed deltas times the chunk's keys.
__device__ inline void advance_warp_state(
    Accumulator (&state)[key_fragments_per_warp],
    const RowFragments& deltas,
    const float (&decays_to_chunk_end)[chunk_rows],
    const float chunk_decay,
    const StagedKeyDimensionRow (&keys)[chunk_rows],
    const std::uint32_t first_warp_key)
{
    const FragmentLane lane = fragment_lane();
    const std::uint32_t lane_index = threadIdx.x % threads_per_warp;
    RowFragments decayed_deltas;

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t element = 0; element < 4; ++element) {
            decayed_deltas[row_fragment][element] =
                __fmul_rn(decays_to_chunk_end[accumulator_chunk_row(lane, row_fragment, element)], deltas[row_fragment][element]);
        }
    }

    const SplitAFragment operand = split_a_fragment(decayed_deltas[0], decayed_deltas[1]);
    /// Lanes 8–15 and 24–31 address the second K half (rows 8–15) of an `ldmatrix.x4.trans` pair of key fragments, lanes 16–31 its
    /// second fragment.
    const std::uint32_t staged_row = (lane_index % ldmatrix_rows) + (ldmatrix_rows * ((lane_index / ldmatrix_rows) % 2));
    const std::uint32_t lane_pair_fragment = lane_index / (2 * ldmatrix_rows);

#pragma unroll
    for (std::size_t fragment = 0; fragment < key_fragments_per_warp; fragment += 2) {
        std::uint32_t key_operands[4];

        cute::SM75_U16x8_LDSM_T::copy(
            staged_vector(&keys[staged_row][first_warp_key + ((fragment + lane_pair_fragment) * mma_n)]),
            key_operands[0],
            key_operands[1],
            key_operands[2],
            key_operands[3]);

#pragma unroll
        for (std::size_t pair_fragment = 0; pair_fragment < 2; ++pair_fragment) {
            Accumulator& cells = state[fragment + pair_fragment];

#pragma unroll
            for (float& cell : cells) {
                cell = __fmul_rn(chunk_decay, cell);
            }

            accumulate_split_a(cells, operand, key_operands[2 * pair_fragment], key_operands[(2 * pair_fragment) + 1]);
        }
    }
}

}

#endif
