#ifndef MIST_DELTA_RULE_TENSOR_CORE_CHUNK_CUH
#define MIST_DELTA_RULE_TENSOR_CORE_CHUNK_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/numeric/int.hpp>
#include <cute/pointer.hpp>
#include <vector_types.h>

#include "delta_rule_chunks.cuh"
#include "reductions.cuh"

namespace mist::delta_rule_tensor_cores {

constexpr std::uint32_t tile_columns = MIST_DELTA_RULE_TILE_COLUMNS;
/// The N of `SM80_16x8x16_F32BF16BF16F32_TN`: the chunk rows or state keys of one accumulator fragment (vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp`).
constexpr std::uint32_t fragment_columns = 8;
/// The K of `SM80_16x8x16_F32BF16BF16F32_TN`.
constexpr std::uint32_t k_step = 16;
constexpr std::uint32_t chunk_rows = tokens_per_delta_rule_chunk;
constexpr std::uint32_t row_fragments = chunk_rows / fragment_columns;
constexpr std::uint32_t max_key_dimension = MIST_DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION;
constexpr std::uint32_t warps_per_tile = MIST_DELTA_RULE_WARPS_PER_TILE;
constexpr std::uint32_t keys_per_warp = max_key_dimension / warps_per_tile;
constexpr std::uint32_t key_fragments_per_warp = keys_per_warp / fragment_columns;
constexpr std::uint32_t k_steps_per_warp = keys_per_warp / k_step;
constexpr std::uint32_t bf16_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);
/// Rows of one `ldmatrix` matrix (`SM75_U32x4_LDSM_N`, vendored CUTLASS v4.8.1 `cute/arch/copy_sm75.hpp`).
constexpr std::uint32_t ldmatrix_rows = 8;
/// One 16-byte vector past each staged row, so the eight rows an `ldmatrix` matrix reads start in different banks (Nsight Compute Profiling Guide of CUDA 13.2, "Hardware Model", "Memory": 32 banks of 4 bytes).
constexpr std::uint32_t staged_key_row_elements = max_key_dimension + bf16_per_vector;
/// Eight floats past each staged row of chunk weights, so the 16 lanes of a half warp reading two floats each of four rows hit 32 different banks (same guide and section).
constexpr std::uint32_t staged_weight_row_floats = chunk_rows + 8;

static_assert(tile_columns == 16);
static_assert(chunk_rows == k_step);
static_assert(row_fragments == 2);
static_assert(max_key_dimension % (warps_per_tile * k_step) == 0);
static_assert(key_fragments_per_warp % 2 == 0);
static_assert(warps_per_tile >= row_fragments);

using Accumulator = float[4];
using RowFragments = Accumulator[row_fragments];
using StagedKeyRow = __nv_bfloat16[staged_key_row_elements];
using StagedWeightRow = float[staged_weight_row_floats];

struct SplitOperand {
    std::uint32_t high;
    std::uint32_t low;
};

struct SplitMatrixOperand {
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

__device__ inline FragmentLane fragment_lane()
{
    /// Lanes of one group of `SM80_16x8x16_F32BF16BF16F32_TN`'s fragment layouts: lane = 4 × group + thread in group (PTX ISA 9.2, "Matrix Fragments for mma.m16n8k16").
    constexpr std::uint32_t lanes_per_group = 4;
    const std::uint32_t lane = threadIdx.x % threads_per_warp;

    return FragmentLane {lane / lanes_per_group, lane % lanes_per_group};
}

__device__ inline std::uint32_t accumulator_row(const FragmentLane lane, const std::uint32_t row_fragment, const std::uint32_t element)
{
    return (row_fragment * fragment_columns) + (2 * lane.thread_in_group) + (element % 2);
}

__device__ inline std::uint32_t accumulator_column(const FragmentLane lane, const std::uint32_t element)
{
    return lane.group + (fragment_columns * (element / 2));
}

__device__ inline std::uint32_t packed_bf16_pair(const float even, const float odd)
{
    const __nv_bfloat162 pair = __floats2bfloat162_rn(even, odd);
    std::uint32_t bits;

    std::memcpy(&bits, &pair, sizeof(bits));

    return bits;
}

__device__ inline SplitOperand split_pair(const float even, const float odd)
{
    /// A BF16 is the high 16 bits of an F32 (CUDA 13.2's `cuda_bf16.hpp`: `shl.b32` widens a pair's low element, `and.b32` with `0xffff0000` its high one).
    constexpr std::uint32_t low_bf16_shift = 16;
    constexpr std::uint32_t high_bf16_mask = 0xFFFF0000U;
    const std::uint32_t high = packed_bf16_pair(even, odd);

    return SplitOperand {
        high,
        packed_bf16_pair(__fsub_rn(even, __uint_as_float(high << low_bf16_shift)), __fsub_rn(odd, __uint_as_float(high & high_bf16_mask))),
    };
}

__device__ inline SplitMatrixOperand split_matrix_operand(const Accumulator& first_k_half, const Accumulator& second_k_half)
{
    const SplitOperand operands[4] = {
        split_pair(first_k_half[0], first_k_half[1]),
        split_pair(first_k_half[2], first_k_half[3]),
        split_pair(second_k_half[0], second_k_half[1]),
        split_pair(second_k_half[2], second_k_half[3]),
    };
    SplitMatrixOperand split {};

#pragma unroll
    for (std::uint32_t reg = 0; reg < 4; ++reg) {
        split.high[reg] = operands[reg].high;
        split.low[reg] = operands[reg].low;
    }

    return split;
}

__device__ inline void accumulate(Accumulator& accumulator, const std::uint32_t (&a)[4], const std::uint32_t b0, const std::uint32_t b1)
{
    cute::SM80_16x8x16_F32BF16BF16F32_TN::fma(
        accumulator[0],
        accumulator[1],
        accumulator[2],
        accumulator[3],
        a[0],
        a[1],
        a[2],
        a[3],
        b0,
        b1,
        accumulator[0],
        accumulator[1],
        accumulator[2],
        accumulator[3]);
}

/// A split operand's low parts, then its high parts, chained onto the accumulator: the smaller terms first.
__device__ inline void accumulate_split(Accumulator& accumulator, const SplitMatrixOperand& operand, const std::uint32_t b0, const std::uint32_t b1)
{
    accumulate(accumulator, operand.low, b0, b1);
    accumulate(accumulator, operand.high, b0, b1);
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
    for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t element = 0; element < 4; ++element) {
            fragments[row_fragment][element] = 0.0F;
        }
    }
}

__device__ inline const cute::uint128_t& staged_vector(const __nv_bfloat16* const first_element)
{
    return *cute::recast_ptr<const cute::uint128_t>(first_element);
}

/// Projects the warp's keys of the state onto the staged key and query rows: per row fragment one chain over the warp's K steps, each
/// adding the state's low, then its high BF16 parts.
__device__ inline void project_warp_state(
    const Accumulator (&state)[key_fragments_per_warp],
    const StagedKeyRow (&keys)[chunk_rows],
    const StagedKeyRow (&queries)[chunk_rows],
    const std::uint32_t first_warp_key,
    const bool (&row_fragment_has_new_rows)[row_fragments],
    ChunkProjections& projections)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    /// Lanes 0–15 address the 16 rows of the K step's first eight keys, lanes 16–31 those of its second eight.
    const std::uint32_t staged_row = lane % chunk_rows;
    const std::uint32_t staged_key_half = lane / chunk_rows;

    zero_row_fragments(projections.onto_keys);
    zero_row_fragments(projections.onto_queries);

#pragma unroll
    for (std::uint32_t step = 0; step < k_steps_per_warp; ++step) {
        const SplitMatrixOperand state_operand = split_matrix_operand(state[2 * step], state[(2 * step) + 1]);
        const std::uint32_t first_key = first_warp_key + (step * k_step) + (staged_key_half * ldmatrix_rows);
        std::uint32_t key_operands[4];
        std::uint32_t query_operands[4];

        cute::SM75_U32x4_LDSM_N::copy(
            staged_vector(&keys[staged_row][first_key]), key_operands[0], key_operands[1], key_operands[2], key_operands[3]);
        cute::SM75_U32x4_LDSM_N::copy(
            staged_vector(&queries[staged_row][first_key]), query_operands[0], query_operands[1], query_operands[2], query_operands[3]);

#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
            if (row_fragment_has_new_rows[row_fragment]) {
                accumulate_split(
                    projections.onto_keys[row_fragment], state_operand, key_operands[row_fragment], key_operands[row_fragment + row_fragments]);
                accumulate_split(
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

/// Chains onto the accumulator a matrix operand split into high and low BF16 parts times the transposed chunk-weight rows of one row
/// fragment, split the same way: low × high, high × low, then high × high. Rows from the chunk's row end on weigh zero: a chunk stages
/// no weights there.
__device__ inline void accumulate_split_product(
    Accumulator& accumulator,
    const SplitMatrixOperand& operand,
    const StagedWeightRow (&weight_rows)[chunk_rows],
    const FragmentLane lane,
    const std::uint32_t row_fragment,
    const std::uint32_t row_end)
{
    const std::uint32_t row_index = (row_fragment * fragment_columns) + lane.group;
    const StagedWeightRow& row = weight_rows[row_index];
    const bool row_is_staged = row_index < row_end;
    const SplitOperand first =
        row_is_staged ? split_pair(row[2 * lane.thread_in_group], row[(2 * lane.thread_in_group) + 1]) : SplitOperand {0U, 0U};
    const SplitOperand second = row_is_staged
        ? split_pair(row[k_step / 2 + (2 * lane.thread_in_group)], row[k_step / 2 + (2 * lane.thread_in_group) + 1])
        : SplitOperand {0U, 0U};

    accumulate(accumulator, operand.low, first.high, second.high);
    accumulate(accumulator, operand.high, first.low, second.low);
    accumulate(accumulator, operand.high, first.high, second.high);
}

/// V_new = T·R: each row's delta mixes the residuals of its own and earlier rows by the chunk's residual weights.
__device__ inline void derive_deltas(
    const RowFragments& residuals,
    const StagedWeightRow (&residual_weights)[chunk_rows],
    const FragmentLane lane,
    const std::uint32_t row_end,
    const bool (&row_fragment_has_rows)[row_fragments],
    RowFragments& deltas)
{
    const SplitMatrixOperand operand = split_matrix_operand(residuals[0], residuals[1]);

    zero_row_fragments(deltas);

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < row_fragments; ++row_fragment) {
        if (row_fragment_has_rows[row_fragment]) {
            accumulate_split_product(deltas[row_fragment], operand, residual_weights, lane, row_fragment, row_end);
        }
    }
}

/// O = Γ·SQ + (QKᵀΓ ⊙ M)·V_new for one row fragment, from its query projections already scaled by the decays since the chunk start.
__device__ inline void accumulate_outputs(
    Accumulator& outputs,
    const RowFragments& deltas,
    const StagedWeightRow (&query_weights)[chunk_rows],
    const FragmentLane lane,
    const std::uint32_t row_fragment,
    const std::uint32_t row_end)
{
    accumulate_split_product(outputs, split_matrix_operand(deltas[0], deltas[1]), query_weights, lane, row_fragment, row_end);
}

/// S ← γS + (Γ_end V_new)ᵀK on the warp's keys: each key fragment starts from its decayed state and chains the low, then the high
/// BF16 parts of the decayed deltas times the chunk's keys.
__device__ inline void advance_warp_state(
    Accumulator (&state)[key_fragments_per_warp],
    const RowFragments& deltas,
    const float (&decays_to_chunk_end)[chunk_rows],
    const float chunk_decay,
    const StagedKeyRow (&keys)[chunk_rows],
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
                __fmul_rn(decays_to_chunk_end[accumulator_row(lane, row_fragment, element)], deltas[row_fragment][element]);
        }
    }

    const SplitMatrixOperand operand = split_matrix_operand(decayed_deltas[0], decayed_deltas[1]);
    /// Lanes 8–15 and 24–31 address the second K half (rows 8–15) of an `ldmatrix.x4.trans` pair of key fragments, lanes 16–31 its
    /// second fragment.
    const std::uint32_t staged_row = (lane_index % ldmatrix_rows) + (ldmatrix_rows * ((lane_index / ldmatrix_rows) % 2));
    const std::uint32_t staged_fragment = lane_index / (2 * ldmatrix_rows);

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < key_fragments_per_warp; fragment += 2) {
        std::uint32_t key_operands[4];

        cute::SM75_U16x8_LDSM_T::copy(
            staged_vector(&keys[staged_row][first_warp_key + ((fragment + staged_fragment) * fragment_columns)]),
            key_operands[0],
            key_operands[1],
            key_operands[2],
            key_operands[3]);

#pragma unroll
        for (std::uint32_t pair_fragment = 0; pair_fragment < 2; ++pair_fragment) {
            Accumulator& cells = state[fragment + pair_fragment];

#pragma unroll
            for (std::uint32_t element = 0; element < 4; ++element) {
                cells[element] = __fmul_rn(chunk_decay, cells[element]);
            }

            accumulate_split(cells, operand, key_operands[2 * pair_fragment], key_operands[(2 * pair_fragment) + 1]);
        }
    }
}

}

#endif
