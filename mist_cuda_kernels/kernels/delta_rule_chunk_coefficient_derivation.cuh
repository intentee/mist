#ifndef MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH
#define MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH

#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace mist::delta_rule_chunk_coefficient_derivation {


constexpr std::uint32_t chunk_tokens = mist::tokens_per_delta_rule_chunk;
constexpr std::uint32_t max_key_dimension = MIST_DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION;
constexpr std::uint32_t max_key_elements_per_lane = max_key_dimension / mist::threads_per_warp;
constexpr unsigned int threads_per_block = chunk_tokens * mist::threads_per_warp;
/// One FMA chain per float of a `float4` load, as the assertion against `floats_per_vector` below requires.
constexpr std::uint32_t independent_fma_chains = 4;
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);
constexpr std::uint32_t staged_row_floats = max_key_dimension + floats_per_vector;

constexpr std::uint32_t value_heads_per_query_key_head_capacity = threads_per_block / chunk_tokens;

static_assert(independent_fma_chains == floats_per_vector);

static_assert(2 * chunk_tokens <= mist::threads_per_warp);

using LaneKeyElements = float[max_key_elements_per_lane];
using StagedRow = float[staged_row_floats];

struct ChunkCoefficientStaging {
    __align__(16) StagedRow keys[chunk_tokens];
    __align__(16) StagedRow queries[chunk_tokens];
    float key_key_products[chunk_tokens][chunk_tokens];
    float query_key_products[chunk_tokens][chunk_tokens];
    float log_decays_since_chunk_start[value_heads_per_query_key_head_capacity][chunk_tokens];
    float token_betas[value_heads_per_query_key_head_capacity][chunk_tokens];
};

struct QueryKeyRows {
    const __nv_bfloat16* rows;
    std::uint64_t row_column_count;
    std::uint64_t first_query_column;
    std::uint64_t first_key_column;
};

struct NormalizedHeads {
    __nv_bfloat16* queries;
    __nv_bfloat16* keys;
};

struct HeadNormalization {
    float epsilon;
    float query_scale;
};

struct CoefficientHead {
    std::uint32_t query_key_head;
    std::uint32_t query_key_head_count;
    std::uint32_t key_dimension;
};

struct ChunkRowToken {
    std::uint64_t token;
    std::uint32_t row;
};

struct RowDotOperands {
    const float* row_vector;
    const float* chunk_key;
};

struct OpenChunkKeyRows {
    __nv_bfloat16* rows;
};

__device__ inline float lane_sum_of_squares(const LaneKeyElements& elements, const std::uint32_t lane_element_count)
{
    float sum = 0.0F;

#pragma unroll
    for (std::uint32_t element = 0; element < max_key_elements_per_lane; ++element) {
        if (element < lane_element_count) {
            sum = __fmaf_rn(elements[element], elements[element], sum);
        }
    }

    return sum;
}

__device__ inline float inverse_norm(const float sum_of_squares, const float epsilon)
{
    return __fdiv_rn(1.0F, __fsqrt_rn(__fadd_rn(sum_of_squares, epsilon)));
}

__device__ inline void normalize_token_row(
    ChunkCoefficientStaging& staging,
    const QueryKeyRows inputs,
    const NormalizedHeads outputs,
    const HeadNormalization normalization,
    const CoefficientHead head,
    const ChunkRowToken chunk_row_token)
{
    const std::uint64_t token = chunk_row_token.token;
    const std::uint32_t row = chunk_row_token.row;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t lane_element_count =
        lane < head.key_dimension ? (head.key_dimension - lane + mist::threads_per_warp - 1) / mist::threads_per_warp : 0;
    const std::uint64_t head_offset =
        (token * inputs.row_column_count) + (static_cast<std::uint64_t>(head.query_key_head) * head.key_dimension);
    const std::uint64_t output_offset =
        ((token * head.query_key_head_count) + head.query_key_head) * head.key_dimension;
    LaneKeyElements queries;
    LaneKeyElements keys;

#pragma unroll
    for (std::uint32_t element = 0; element < max_key_elements_per_lane; ++element) {
        const std::uint32_t column = lane + (element * mist::threads_per_warp);

        queries[element] = element < lane_element_count ? __bfloat162float(inputs.rows[head_offset + inputs.first_query_column + column]) : 0.0F;
        keys[element] = element < lane_element_count
                            ? __bfloat162float(inputs.rows[head_offset + inputs.first_key_column + column])
                            : 0.0F;
    }

    const float query_inverse_norm = inverse_norm(
        mist::warp_reduction(lane_sum_of_squares(queries, lane_element_count), mist::Sum {}), normalization.epsilon);
    const float key_inverse_norm = inverse_norm(
        mist::warp_reduction(lane_sum_of_squares(keys, lane_element_count), mist::Sum {}), normalization.epsilon);

#pragma unroll
    for (std::uint32_t element = 0; element < max_key_elements_per_lane; ++element) {
        const std::uint32_t column = lane + (element * mist::threads_per_warp);

        if (element < lane_element_count) {
            const __nv_bfloat16 query =
                __float2bfloat16_rn(__fmul_rn(__fmul_rn(queries[element], query_inverse_norm), normalization.query_scale));
            const __nv_bfloat16 key = __float2bfloat16_rn(__fmul_rn(keys[element], key_inverse_norm));

            outputs.queries[output_offset + column] = query;
            outputs.keys[output_offset + column] = key;
            staging.queries[row][column] = __bfloat162float(query);
            staging.keys[row][column] = __bfloat162float(key);
        }
    }
}

__device__ inline void stage_open_chunk_key_row(
    ChunkCoefficientStaging& staging,
    const OpenChunkKeyRows cached_rows,
    const std::uint32_t key_dimension,
    const std::uint32_t row)
{
    for (std::uint32_t column = threadIdx.x % mist::threads_per_warp; column < key_dimension;
         column += mist::threads_per_warp) {
        staging.keys[row][column] =
            __bfloat162float(cached_rows.rows[(static_cast<std::uint64_t>(row) * key_dimension) + column]);
    }
}

__device__ inline float4 loaded_float_vector(const float* const elements)
{
    float4 vector;

    std::memcpy(&vector, __builtin_assume_aligned(elements, sizeof(float4)), sizeof(float4));

    return vector;
}

__device__ inline float row_dot(const RowDotOperands operands, const std::uint32_t key_dimension)
{
    float4 sums = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    for (std::uint32_t first_column = 0; first_column < key_dimension; first_column += floats_per_vector) {
        const float4 left_vector = loaded_float_vector(&operands.row_vector[first_column]);
        const float4 right_vector = loaded_float_vector(&operands.chunk_key[first_column]);

        sums.x = __fmaf_rn(left_vector.x, right_vector.x, sums.x);
        sums.y = __fmaf_rn(left_vector.y, right_vector.y, sums.y);
        sums.z = __fmaf_rn(left_vector.z, right_vector.z, sums.z);
        sums.w = __fmaf_rn(left_vector.w, right_vector.w, sums.w);
    }

    return __fadd_rn(__fadd_rn(sums.x, sums.y), __fadd_rn(sums.z, sums.w));
}

__device__ inline void dot_row_with_chunk_keys(
    ChunkCoefficientStaging& staging,
    const std::uint32_t key_dimension,
    const std::uint32_t row)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    if (lane < chunk_tokens) {
        if (lane < row) {
            staging.key_key_products[row][lane] = row_dot(RowDotOperands {&staging.keys[row][0], &staging.keys[lane][0]}, key_dimension);
        }
    } else if (lane - chunk_tokens <= row) {
        staging.query_key_products[row][lane - chunk_tokens] =
            row_dot(RowDotOperands {&staging.queries[row][0], &staging.keys[lane - chunk_tokens][0]}, key_dimension);
    }
}

__device__ inline void accumulate_log_decays_since_chunk_start(float (&log_decays_of_value_head)[chunk_tokens], const mist::DeltaRuleChunk chunk)
{
    float sum = chunk.first_new_row == 0 ? 0.0F : log_decays_of_value_head[chunk.first_new_row - 1];

    for (std::uint32_t row = chunk.first_new_row; row < chunk.row_end; ++row) {
        sum = __fadd_rn(sum, log_decays_of_value_head[row]);
        log_decays_of_value_head[row] = sum;
    }
}

struct ValueHeadInGroupChunkRow {
    std::uint32_t value_head_in_group;
    std::uint32_t row;
};

__device__ inline void write_row_coefficients(
    const ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunkCoefficients coefficients,
    const ValueHeadInGroupChunkRow value_head_in_group_row,
    const std::uint64_t token_value_head)
{
    const std::uint32_t row = value_head_in_group_row.row;
    const float(&log_decays_since_chunk_start)[chunk_tokens] = staging.log_decays_since_chunk_start[value_head_in_group_row.value_head_in_group];

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    if (lane > row) {
        return;
    }

    const float decay = expf(__fsub_rn(log_decays_since_chunk_start[row], log_decays_since_chunk_start[lane]));
    const std::uint64_t coefficient = (token_value_head * chunk_tokens) + lane;

    if (lane < row) {
        coefficients.key_coefficients[coefficient] =
            __fmul_rn(__fmul_rn(staging.token_betas[value_head_in_group_row.value_head_in_group][row], decay), staging.key_key_products[row][lane]);
    }

    coefficients.query_coefficients[coefficient] = __fmul_rn(decay, staging.query_key_products[row][lane]);

    if (row == chunk_tokens - 1) {
        coefficients.decays_to_chunk_end[coefficient] = decay;
    }

    if (lane == 0) {
        coefficients.decays_since_chunk_start[token_value_head] = expf(log_decays_since_chunk_start[row]);
    }
}

template <bool NewTokenGatesStagedByCaller>
__device__ inline void normalize_and_derive_chunk_coefficients_of_query_key_head(
    ChunkCoefficientStaging& staging,
    const __nv_bfloat16* const input_rows,
    const mist::InputTokenRowColumnCount input_token_row_column_count,
    const mist::FirstInputColumn first_query_column,
    const mist::FirstKeyColumn first_key_column,
    const mist::Epsilon epsilon,
    const mist::NormalizedRowScale query_scale,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::TokenCount token_count,
    const mist::SequenceCount sequence_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::ValueHeadCount value_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    const mist::RecurrentStateFragments<float* const> open_chunk_row_fragments,
    const mist::RecurrentStateFragments<__nv_bfloat16* const> open_chunk_key_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstOpenChunkRowsFragment first_open_chunk_rows_fragment,
    const mist::FirstOpenChunkKeysFragment first_open_chunk_keys_fragment,
    __nv_bfloat16* const normalized_queries,
    __nv_bfloat16* const normalized_keys,
    float* const key_coefficients,
    float* const query_coefficients,
    float* const decays_to_chunk_end,
    float* const decays_since_chunk_start,
    const mist::SegmentChunk segment_chunk,
    const std::uint32_t query_key_head,
    const mist::QueryKeyHeadCount query_key_head_count)
{
    if (segment_chunk.sequence >= sequence_count.value) {
        __trap();
    }

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence(
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_positions,
        token_count,
        sequence_slot_count,
        segment_chunk.sequence);

    if (segment_chunk.chunk_of_segment >= mist::delta_rule_chunk_count(sequence)) {
        __trap();
    }

    const mist::DeltaRuleChunk chunk = mist::delta_rule_chunk(sequence, segment_chunk.chunk_of_segment);
    const CoefficientHead head {query_key_head, query_key_head_count.value, key_dimension.value};
    const std::uint32_t value_heads_per_query_key_head = value_head_count.value / query_key_head_count.value;
    const std::uint64_t sequence_fragments =
        static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const OpenChunkKeyRows open_chunk_key_rows {
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + head.query_key_head]};
    const std::uint32_t row = threadIdx.x / mist::threads_per_warp;
    const bool row_is_new = row >= chunk.first_new_row && row < chunk.row_end;
    const std::uint64_t row_token = chunk.first_new_token + row - chunk.first_new_row;
    const std::uint32_t value_head_in_group_of_thread = threadIdx.x / chunk_tokens;
    const std::uint32_t chunk_row_of_thread = threadIdx.x % chunk_tokens;
    const bool thread_holds_value_head_in_group_row = value_head_in_group_of_thread < value_heads_per_query_key_head;
    const std::uint32_t value_head_of_thread = (head.query_key_head * value_heads_per_query_key_head) + value_head_in_group_of_thread;
    const auto open_chunk_of_thread = [&]() {
        return mist::delta_rule_open_chunk_rows(
            open_chunk_row_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head_of_thread],
            value_dimension);
    };

    if (thread_holds_value_head_in_group_row && chunk_row_of_thread < chunk.first_new_row) {
        staging.log_decays_since_chunk_start[value_head_in_group_of_thread][chunk_row_of_thread] =
            open_chunk_of_thread().log_decays_since_chunk_start[chunk_row_of_thread];
    } else if (!NewTokenGatesStagedByCaller && thread_holds_value_head_in_group_row && chunk_row_of_thread < chunk.row_end) {
        const mist::DeltaRuleTokenGate gate = token_gates
            [((chunk.first_new_token + chunk_row_of_thread - chunk.first_new_row) * value_head_count.value) + value_head_of_thread];

        staging.log_decays_since_chunk_start[value_head_in_group_of_thread][chunk_row_of_thread] = gate.log_decay;
        staging.token_betas[value_head_in_group_of_thread][chunk_row_of_thread] = gate.beta;
    }

    if (row < chunk.first_new_row) {
        stage_open_chunk_key_row(staging, open_chunk_key_rows, key_dimension.value, row);
    } else if (row_is_new) {
        normalize_token_row(
            staging,
            QueryKeyRows {input_rows, input_token_row_column_count.value, first_query_column.value, first_key_column.value},
            NormalizedHeads {normalized_queries, normalized_keys},
            HeadNormalization {__double2float_rn(epsilon.value), __double2float_rn(query_scale.value)},
            head,
            ChunkRowToken {row_token, row});
    }

    __syncthreads();

    if (row_is_new) {
        dot_row_with_chunk_keys(staging, key_dimension.value, row);
    }

    if (threadIdx.x < value_heads_per_query_key_head) {
        accumulate_log_decays_since_chunk_start(staging.log_decays_since_chunk_start[threadIdx.x], chunk);
    }

    __syncthreads();

    if (row_is_new) {
        for (std::uint32_t value_head_in_group = 0; value_head_in_group < value_heads_per_query_key_head; ++value_head_in_group) {
            const std::uint32_t value_head = (head.query_key_head * value_heads_per_query_key_head) + value_head_in_group;

            write_row_coefficients(
                staging,
                mist::DeltaRuleChunkCoefficients {key_coefficients, query_coefficients, decays_to_chunk_end, decays_since_chunk_start},
                ValueHeadInGroupChunkRow {value_head_in_group, row},
                (row_token * value_head_count.value) + value_head);
        }
    }

    if (!mist::delta_rule_chunk_completes(chunk) && thread_holds_value_head_in_group_row && chunk_row_of_thread >= chunk.first_new_row
        && chunk_row_of_thread < chunk.row_end) {
        open_chunk_of_thread().log_decays_since_chunk_start[chunk_row_of_thread] =
            staging.log_decays_since_chunk_start[value_head_in_group_of_thread][chunk_row_of_thread];
    }

    if (!mist::delta_rule_chunk_completes(chunk) && row_is_new) {
        for (std::uint32_t column = threadIdx.x % mist::threads_per_warp; column < key_dimension.value;
             column += mist::threads_per_warp) {
            open_chunk_key_rows.rows[(static_cast<std::uint64_t>(row) * key_dimension.value) + column] =
                __float2bfloat16_rn(staging.keys[row][column]);
        }
    }
}

}

#endif
