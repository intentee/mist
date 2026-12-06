#ifndef MIST_DELTA_RULE_COLUMN_PARTS_CUH
#define MIST_DELTA_RULE_COLUMN_PARTS_CUH

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t delta_rule_part_rows = MIST_DELTA_RULE_COLUMN_PART_ROWS;
constexpr std::uint32_t delta_rule_block_columns = MIST_DELTA_RULE_BLOCK_COLUMNS;
constexpr std::uint32_t delta_rule_max_key_dimension = MIST_DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION;
constexpr unsigned int delta_rule_max_parts_per_column = delta_rule_max_key_dimension / delta_rule_part_rows;
constexpr unsigned int delta_rule_max_threads_per_block = delta_rule_block_columns * delta_rule_max_parts_per_column;
constexpr std::uint32_t bf16_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);

static_assert(delta_rule_part_rows == 2 * bf16_per_vector);

using DeltaRulePartRows = float[delta_rule_part_rows];

struct DeltaRuleColumnPart {
    std::uint32_t block_column;
    std::uint32_t column;
    std::uint32_t part;
    std::uint32_t parts_per_column;
};

struct DeltaRulePartRowPair {
    float even_part_row;
    float odd_part_row;
};

__device__ inline DeltaRulePartRowPair unpacked_bf16_pair(const unsigned int pair)
{
    /// A BF16 is the high 16 bits of an F32, so the pair's low element widens by a 16-bit shift (CUDA 13.2's `cuda_bf16.hpp`: `shl.b32 low_a, %1, 16`).
    constexpr std::uint32_t low_bf16_shift = 16;
    /// The pair's high element already sits in the high 16 bits of an F32 (CUDA 13.2's `cuda_bf16.hpp`: `and.b32 high_a, %1, 0xffff0000U`).
    constexpr unsigned int high_bf16_mask = 0xFFFF0000U;

    return DeltaRulePartRowPair {__uint_as_float(pair << low_bf16_shift), __uint_as_float(pair & high_bf16_mask)};
}

__device__ inline void unpack_bf16_pair(const unsigned int pair, float* const elements)
{
    const DeltaRulePartRowPair unpacked = unpacked_bf16_pair(pair);

    elements[0] = unpacked.even_part_row;
    elements[1] = unpacked.odd_part_row;
}

__device__ inline void unpack_bf16_vector(const uint4 vector, float* const elements)
{
    const unsigned int pairs[4] = {vector.x, vector.y, vector.z, vector.w};

#pragma unroll
    for (std::size_t pair = 0; pair < 4; ++pair) {
        unpack_bf16_pair(pairs[pair], &elements[2 * pair]);
    }
}

__device__ inline uint4 loaded_bf16_vector(const __nv_bfloat16* const elements)
{
    uint4 vector;

    std::memcpy(&vector, __builtin_assume_aligned(elements, sizeof(uint4)), sizeof(uint4));

    return vector;
}

template <std::uint32_t ProjectionCount>
__device__ inline void sum_delta_rule_column_parts_of_projections(float (&projections)[ProjectionCount], const DeltaRuleColumnPart column_part)
{
#pragma unroll
    for (unsigned int lane_offset = delta_rule_max_parts_per_column / 2; lane_offset > 0; lane_offset /= 2) {
        if (lane_offset < column_part.parts_per_column) {
#pragma unroll
            for (std::uint32_t projection = 0; projection < ProjectionCount; ++projection) {
                projections[projection] =
                    __fadd_rn(projections[projection], __shfl_xor_sync(full_warp_mask, projections[projection], static_cast<int>(lane_offset)));
            }
        }
    }
}

template <std::uint32_t ProjectionCount, typename PartRowPairOf>
__device__ inline void project_delta_rule_part_state(
    const DeltaRulePartRows& state,
    const PartRowPairOf part_row_pair_of,
    float (&projections)[ProjectionCount])
{
#pragma unroll
    for (std::uint32_t projection = 0; projection < ProjectionCount; ++projection) {
        projections[projection] = 0.0F;
    }

#pragma unroll
    for (std::uint32_t pair = 0; pair < delta_rule_part_rows / 2; ++pair) {
        const std::uint32_t even_part_row = 2 * pair;
        DeltaRulePartRowPair pairs[ProjectionCount];

#pragma unroll
        for (std::uint32_t projection = 0; projection < ProjectionCount; ++projection) {
            pairs[projection] = part_row_pair_of(projection, pair);
        }

#pragma unroll
        for (std::uint32_t projection = 0; projection < ProjectionCount; ++projection) {
            projections[projection] = __fmaf_rn(state[even_part_row], pairs[projection].even_part_row, projections[projection]);
        }

#pragma unroll
        for (std::uint32_t projection = 0; projection < ProjectionCount; ++projection) {
            projections[projection] = __fmaf_rn(state[even_part_row + 1], pairs[projection].odd_part_row, projections[projection]);
        }
    }
}

__device__ inline float delta_rule_scaled_value_residual(const float beta, const float value, const float decay, const float key_projection)
{
    return __fmul_rn(beta, __fsub_rn(value, __fmul_rn(decay, key_projection)));
}

__device__ inline float delta_rule_forward_substitution_step(const float delta, const float key_coefficient, const float earlier_delta)
{
    return __fmaf_rn(-key_coefficient, earlier_delta, delta);
}

__device__ inline float delta_rule_output_of_chunk_start_state(const float decay, const float query_projection)
{
    return __fmul_rn(decay, query_projection);
}

__device__ inline float delta_rule_output_with_chunk_row_term(const float output, const float query_coefficient, const float delta)
{
    return __fmaf_rn(query_coefficient, delta, output);
}

__device__ inline void decay_delta_rule_state(DeltaRulePartRows& state, const float chunk_decay)
{
    for (float& cell : state) {
        cell = __fmul_rn(chunk_decay, cell);
    }
}

__device__ inline void add_chunk_row_to_delta_rule_state(
    DeltaRulePartRows& state,
    const DeltaRulePartRows& keys,
    const float chunk_end_decay,
    const float delta)
{
    const float decayed_delta = __fmul_rn(chunk_end_decay, delta);

#pragma unroll
    for (std::uint32_t part_row = 0; part_row < delta_rule_part_rows; ++part_row) {
        state[part_row] = __fmaf_rn(keys[part_row], decayed_delta, state[part_row]);
    }
}

__device__ inline void load_delta_rule_part_state(
    const float* const column_state,
    const DeltaRuleColumnPart column_part,
    const std::uint32_t key_dimension,
    DeltaRulePartRows& state)
{
#pragma unroll
    for (std::size_t vector = 0; vector < delta_rule_part_rows / floats_per_vector; ++vector) {
        const std::size_t first_row =
            (static_cast<std::size_t>(column_part.part) * delta_rule_part_rows) + (vector * floats_per_vector);
        float4 values = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

        if (first_row < key_dimension) {
            std::memcpy(&values, __builtin_assume_aligned(&column_state[first_row], sizeof(float4)), sizeof(float4));
        }

        state[vector * floats_per_vector] = values.x;
        state[(vector * floats_per_vector) + 1] = values.y;
        state[(vector * floats_per_vector) + 2] = values.z;
        state[(vector * floats_per_vector) + 3] = values.w;
    }
}

__device__ inline void store_delta_rule_part_state(
    const DeltaRulePartRows& state,
    const DeltaRuleColumnPart column_part,
    const std::uint32_t key_dimension,
    float* const column_state)
{
#pragma unroll
    for (std::size_t vector = 0; vector < delta_rule_part_rows / floats_per_vector; ++vector) {
        const std::size_t first_row =
            (static_cast<std::size_t>(column_part.part) * delta_rule_part_rows) + (vector * floats_per_vector);
        const float4 values = make_float4(
            state[vector * floats_per_vector],
            state[(vector * floats_per_vector) + 1],
            state[(vector * floats_per_vector) + 2],
            state[(vector * floats_per_vector) + 3]);

        if (first_row < key_dimension) {
            std::memcpy(__builtin_assume_aligned(&column_state[first_row], sizeof(float4)), &values, sizeof(float4));
        }
    }
}

}

#endif
