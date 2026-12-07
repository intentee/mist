#ifndef MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH
#define MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH

#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_pipeline_primitives.h>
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
/// Value heads whose key coefficients one pass stages for their residual weights: every catalogued group in one pass, the largest
/// being Qwen3.8-27B's 3 value heads per query-key head (48 / 16, `mist_model_variant_qwen3_8_27b`), in 4 KB of shared memory.
constexpr std::uint32_t residual_weight_value_heads_per_pass = 4;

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
    float key_coefficients[residual_weight_value_heads_per_pass][chunk_tokens][chunk_tokens];
    __align__(16) float open_chunk_residual_weights[residual_weight_value_heads_per_pass][chunk_tokens][chunk_tokens];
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

__device__ inline float decay_between_rows(const float (&log_decays_since_chunk_start)[chunk_tokens], const std::uint32_t row, const std::uint32_t earlier_row)
{
    return expf(__fsub_rn(log_decays_since_chunk_start[row], log_decays_since_chunk_start[earlier_row]));
}

/// Stages the open chunk's residual weights, the rows before the first new one, of one pass's value heads: copies issued before the
/// barriers that they would otherwise wait behind.
template <typename OpenChunkOfValueHeadInGroup>
__device__ inline void stage_open_chunk_residual_weights(
    ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunk chunk,
    const std::uint32_t pass_first_value_head,
    const std::uint32_t value_heads_per_query_key_head,
    const OpenChunkOfValueHeadInGroup& open_chunk_of_value_head_in_group,
    const std::uint32_t coefficient_threads)
{
    constexpr std::uint32_t vectors_per_row = chunk_tokens / floats_per_vector;
    const std::uint32_t pass_value_heads = value_heads_per_query_key_head - pass_first_value_head < residual_weight_value_heads_per_pass
        ? value_heads_per_query_key_head - pass_first_value_head
        : residual_weight_value_heads_per_pass;
    const std::uint32_t vectors_per_value_head = chunk.first_new_row * vectors_per_row;

    for (std::uint32_t vector = threadIdx.x; threadIdx.x < coefficient_threads && vector < pass_value_heads * vectors_per_value_head;
         vector += coefficient_threads) {
        const std::uint32_t pass_slot = vector / vectors_per_value_head;
        const std::uint32_t row = (vector % vectors_per_value_head) / vectors_per_row;
        const std::uint32_t first_weight = (vector % vectors_per_row) * floats_per_vector;

        __pipeline_memcpy_async(
            &staging.open_chunk_residual_weights[pass_slot][row][first_weight],
            &open_chunk_of_value_head_in_group(pass_first_value_head + pass_slot)
                 .residual_weights[(static_cast<std::uint64_t>(row) * chunk_tokens) + first_weight],
            sizeof(float4));
    }
}

struct ResidualWeightDestinations {
    float* new_rows;
    std::uint64_t first_new_row_token_value_head;
    std::uint32_t value_head_count;
    float* open_chunk_rows;
};

/// Column `lane` of T = (I + KC)⁻¹ for the chunk's rows up to the last new one, by forward substitution with the earlier rows of the
/// column in ascending order: rows before the first new one from the open chunk, new rows written to their tokens and, while the chunk
/// stays open, to the open chunk.
__device__ inline void derive_residual_weights_of_value_head(
    const float (&key_coefficients)[chunk_tokens][chunk_tokens],
    const mist::DeltaRuleChunk chunk,
    const ResidualWeightDestinations destinations,
    const float (&open_chunk_weights)[chunk_tokens][chunk_tokens])
{
    const std::uint32_t column = threadIdx.x % mist::threads_per_warp;

    if (column >= chunk_tokens) {
        return;
    }

    float weights[chunk_tokens];

#pragma unroll
    for (std::uint32_t row = 0; row < chunk_tokens; ++row) {
        if (row < chunk.first_new_row) {
            weights[row] = open_chunk_weights[row][column];
        } else if (row < chunk.row_end) {
            float correction = 0.0F;

#pragma unroll
            for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
                correction = __fmaf_rn(key_coefficients[row][earlier_row], weights[earlier_row], correction);
            }

            weights[row] = __fsub_rn(row == column ? 1.0F : 0.0F, correction);

            const std::uint64_t token_value_head = destinations.first_new_row_token_value_head +
                                                   (static_cast<std::uint64_t>(row - chunk.first_new_row) * destinations.value_head_count);

            destinations.new_rows[(token_value_head * chunk_tokens) + column] = weights[row];

            if (!mist::delta_rule_chunk_completes(chunk)) {
                destinations.open_chunk_rows[(static_cast<std::uint64_t>(row) * chunk_tokens) + column] = weights[row];
            }
        } else {
            weights[row] = 0.0F;
        }
    }
}

/// Writes row r's query coefficients and decays, and stages its key coefficients β_r Γ_re (k_r · k_e) for the residual weights.
__device__ inline void write_row_coefficients(
    const ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunkCoefficients coefficients,
    const ValueHeadInGroupChunkRow value_head_in_group_row,
    const std::uint64_t token_value_head,
    float (&staged_key_coefficients)[chunk_tokens])
{
    const std::uint32_t row = value_head_in_group_row.row;
    const float(&log_decays_since_chunk_start)[chunk_tokens] = staging.log_decays_since_chunk_start[value_head_in_group_row.value_head_in_group];

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    if (lane >= chunk_tokens) {
        return;
    }

    const std::uint64_t coefficient = (token_value_head * chunk_tokens) + lane;

    if (lane > row) {
        coefficients.query_coefficients[coefficient] = 0.0F;

        return;
    }

    const float decay = decay_between_rows(log_decays_since_chunk_start, row, lane);

    if (lane < row) {
        staged_key_coefficients[lane] =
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

template <bool NewTokenGatesStagedByCaller, std::uint32_t CoefficientWarps>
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
    float* const residual_weights,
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
    constexpr std::uint32_t coefficient_threads = CoefficientWarps * mist::threads_per_warp;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const bool warp_derives_coefficients = warp < CoefficientWarps;
    const auto row_token_of = [&](const std::uint32_t row) {
        return static_cast<std::uint64_t>(chunk.first_new_token) + row - chunk.first_new_row;
    };
    const auto row_is_new = [&](const std::uint32_t row) { return row >= chunk.first_new_row && row < chunk.row_end; };
    const auto open_chunk_of_value_head_in_group = [&](const std::uint32_t value_head_in_group) {
        return mist::delta_rule_open_chunk_rows(
            open_chunk_row_fragments.elements
                [sequence_fragments + first_open_chunk_rows_fragment.value + (head.query_key_head * value_heads_per_query_key_head) +
                 value_head_in_group],
            value_dimension);
    };

    stage_open_chunk_residual_weights(staging, chunk, 0, value_heads_per_query_key_head, open_chunk_of_value_head_in_group, coefficient_threads);
    __pipeline_commit();

    for (std::uint32_t pair = threadIdx.x; warp_derives_coefficients && pair < value_heads_per_query_key_head * chunk_tokens;
         pair += coefficient_threads) {
        const std::uint32_t value_head_in_group = pair / chunk_tokens;
        const std::uint32_t row = pair % chunk_tokens;

        if (row < chunk.first_new_row) {
            staging.log_decays_since_chunk_start[value_head_in_group][row] =
                open_chunk_of_value_head_in_group(value_head_in_group).log_decays_since_chunk_start[row];
        } else if (!NewTokenGatesStagedByCaller && row < chunk.row_end) {
            const mist::DeltaRuleTokenGate gate = token_gates
                [(row_token_of(row) * value_head_count.value) + (head.query_key_head * value_heads_per_query_key_head) + value_head_in_group];

            staging.log_decays_since_chunk_start[value_head_in_group][row] = gate.log_decay;
            staging.token_betas[value_head_in_group][row] = gate.beta;
        }
    }

    for (std::uint32_t row = warp; warp_derives_coefficients && row < chunk.row_end; row += CoefficientWarps) {
        if (row < chunk.first_new_row) {
            stage_open_chunk_key_row(staging, open_chunk_key_rows, key_dimension.value, row);
        } else {
            normalize_token_row(
                staging,
                QueryKeyRows {input_rows, input_token_row_column_count.value, first_query_column.value, first_key_column.value},
                NormalizedHeads {normalized_queries, normalized_keys},
                HeadNormalization {__double2float_rn(epsilon.value), __double2float_rn(query_scale.value)},
                head,
                ChunkRowToken {row_token_of(row), row});
        }
    }

    __pipeline_wait_prior(0);
    __syncthreads();

    for (std::uint32_t row = chunk.first_new_row + warp; warp_derives_coefficients && row < chunk.row_end; row += CoefficientWarps) {
        dot_row_with_chunk_keys(staging, key_dimension.value, row);
    }

    if (threadIdx.x < value_heads_per_query_key_head) {
        accumulate_log_decays_since_chunk_start(staging.log_decays_since_chunk_start[threadIdx.x], chunk);
    }

    __syncthreads();

    for (std::uint32_t pass_first_value_head = 0; pass_first_value_head < value_heads_per_query_key_head;
         pass_first_value_head += residual_weight_value_heads_per_pass) {
        const std::uint32_t pass_value_heads = value_heads_per_query_key_head - pass_first_value_head < residual_weight_value_heads_per_pass
            ? value_heads_per_query_key_head - pass_first_value_head
            : residual_weight_value_heads_per_pass;

        if (pass_first_value_head > 0) {
            stage_open_chunk_residual_weights(
                staging, chunk, pass_first_value_head, value_heads_per_query_key_head, open_chunk_of_value_head_in_group, coefficient_threads);
            __pipeline_commit();
            __pipeline_wait_prior(0);
        }

        for (std::uint32_t row = chunk.first_new_row + warp; warp_derives_coefficients && row < chunk.row_end; row += CoefficientWarps) {
            for (std::uint32_t pass_slot = 0; pass_slot < pass_value_heads; ++pass_slot) {
                const std::uint32_t value_head_in_group = pass_first_value_head + pass_slot;
                const std::uint32_t value_head = (head.query_key_head * value_heads_per_query_key_head) + value_head_in_group;

                write_row_coefficients(
                    staging,
                    mist::DeltaRuleChunkCoefficients {residual_weights, query_coefficients, decays_to_chunk_end, decays_since_chunk_start},
                    ValueHeadInGroupChunkRow {value_head_in_group, row},
                    (row_token_of(row) * value_head_count.value) + value_head,
                    staging.key_coefficients[pass_slot][row]);
            }
        }

        __syncthreads();

        if (warp < pass_value_heads) {
            const std::uint32_t value_head = (head.query_key_head * value_heads_per_query_key_head) + pass_first_value_head + warp;

            derive_residual_weights_of_value_head(
                staging.key_coefficients[warp],
                chunk,
                ResidualWeightDestinations {
                    residual_weights,
                    (static_cast<std::uint64_t>(chunk.first_new_token) * value_head_count.value) + value_head,
                    value_head_count.value,
                    open_chunk_of_value_head_in_group(pass_first_value_head + warp).residual_weights,
                },
                staging.open_chunk_residual_weights[warp]);
        }

        __syncthreads();
    }

    if (mist::delta_rule_chunk_completes(chunk)) {
        return;
    }

    for (std::uint32_t pair = threadIdx.x; warp_derives_coefficients && pair < value_heads_per_query_key_head * chunk_tokens;
         pair += coefficient_threads) {
        const std::uint32_t value_head_in_group = pair / chunk_tokens;
        const std::uint32_t row = pair % chunk_tokens;

        if (row_is_new(row)) {
            open_chunk_of_value_head_in_group(value_head_in_group).log_decays_since_chunk_start[row] =
                staging.log_decays_since_chunk_start[value_head_in_group][row];
        }
    }

    for (std::uint32_t row = chunk.first_new_row + warp; warp_derives_coefficients && row < chunk.row_end; row += CoefficientWarps) {
        for (std::uint32_t column = threadIdx.x % mist::threads_per_warp; column < key_dimension.value;
             column += mist::threads_per_warp) {
            open_chunk_key_rows.rows[(static_cast<std::uint64_t>(row) * key_dimension.value) + column] =
                __float2bfloat16_rn(staging.keys[row][column]);
        }
    }
}

}

#endif
