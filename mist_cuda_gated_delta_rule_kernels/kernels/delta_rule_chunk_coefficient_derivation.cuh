#ifndef MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH
#define MIST_DELTA_RULE_CHUNK_COEFFICIENT_DERIVATION_CUH

#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_pipeline_primitives.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "delta_rule_chunks.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace mist::delta_rule_chunk_coefficient_derivation {

constexpr std::uint32_t chunk_rows = mist::tokens_per_delta_rule_chunk;
constexpr std::uint32_t max_key_dimension = MIST_DELTA_RULE_MAX_KEY_DIMENSION;
constexpr std::uint32_t max_key_elements_per_lane = max_key_dimension / mist::threads_per_warp;
constexpr unsigned int threads_per_block = chunk_rows * mist::threads_per_warp;
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);
/// Four BF16 values of each operand per step of a row dot, one for each of its independent FMA chains.
constexpr std::uint32_t bf16_per_dot_group = 4;
constexpr std::uint32_t bf16_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::uint32_t bf16_per_smallest_staged_copy = MIST_DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;
constexpr std::uint32_t bf16_per_largest_staged_copy = MIST_DELTA_RULE_LARGEST_STAGED_COPY_BYTES / sizeof(__nv_bfloat16);
/// One 16-byte vector past each staged row, the least padding that keeps 16-byte copies aligned: the 16 rows a warp's lanes dot at one
/// column fall into 8 bank pairs, two rows each, against one pair for all 16 rows unpadded (Nsight Compute Profiling Guide of CUDA 13.2,
/// "Hardware Model", "Memory": 32 banks of 4 bytes).
constexpr std::uint32_t staged_key_dimension_row_bf16 = max_key_dimension + bf16_per_vector;

constexpr std::uint32_t value_heads_per_query_key_head_capacity = MIST_DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY;

static_assert(bf16_per_dot_group == floats_per_vector);

static_assert(2 * chunk_rows <= mist::threads_per_warp);

using LaneKeyElements = float[max_key_elements_per_lane];
using StagedKeyDimensionRow = __nv_bfloat16[staged_key_dimension_row_bf16];

struct ChunkCoefficientStaging {
    __align__(16) StagedKeyDimensionRow keys[chunk_rows];
    __align__(16) StagedKeyDimensionRow queries[chunk_rows];
    float key_key_products[chunk_rows][chunk_rows];
    float query_key_products[chunk_rows][chunk_rows];
    float log_decays_since_chunk_start[value_heads_per_query_key_head_capacity][chunk_rows];
    float token_betas[value_heads_per_query_key_head_capacity][chunk_rows];
    float key_coefficients[value_heads_per_query_key_head_capacity][chunk_rows][chunk_rows];
    __align__(16) float open_chunk_residual_weights[value_heads_per_query_key_head_capacity][chunk_rows][chunk_rows];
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
    const __nv_bfloat16* row_vector;
    const __nv_bfloat16* chunk_key;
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
            staging.queries[row][column] = query;
            staging.keys[row][column] = key;
        }
    }
}

__device__ inline void stage_open_chunk_key_row(
    ChunkCoefficientStaging& staging,
    const OpenChunkKeyRows cached_rows,
    const std::uint32_t key_dimension,
    const std::uint32_t row)
{
    const std::uint32_t bf16_per_copy = key_dimension % bf16_per_largest_staged_copy == 0 ? bf16_per_largest_staged_copy : bf16_per_smallest_staged_copy;

    for (std::uint32_t first_column = (threadIdx.x % mist::threads_per_warp) * bf16_per_copy; first_column < key_dimension;
         first_column += mist::threads_per_warp * bf16_per_copy) {
        __pipeline_memcpy_async(
            &staging.keys[row][first_column],
            &cached_rows.rows[(static_cast<std::uint64_t>(row) * key_dimension) + first_column],
            bf16_per_copy * sizeof(__nv_bfloat16));
    }
}

__device__ inline float4 loaded_dot_group(const __nv_bfloat16* const elements)
{
    std::uint32_t pairs[2] = {};

    std::memcpy(&pairs[0], __builtin_assume_aligned(elements, sizeof(pairs)), sizeof(pairs));

    return make_float4(
        mist::even_bf16_of_pair(pairs[0]), mist::odd_bf16_of_pair(pairs[0]), mist::even_bf16_of_pair(pairs[1]), mist::odd_bf16_of_pair(pairs[1]));
}

__device__ inline float row_dot(const RowDotOperands operands, const std::uint32_t key_dimension)
{
    float4 sums = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    for (std::uint32_t first_column = 0; first_column < key_dimension; first_column += bf16_per_dot_group) {
        const float4 left_vector = loaded_dot_group(&operands.row_vector[first_column]);
        const float4 right_vector = loaded_dot_group(&operands.chunk_key[first_column]);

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

    if (lane < chunk_rows) {
        if (lane < row) {
            staging.key_key_products[row][lane] = row_dot(RowDotOperands {&staging.keys[row][0], &staging.keys[lane][0]}, key_dimension);
        }
    } else if (lane - chunk_rows <= row) {
        staging.query_key_products[row][lane - chunk_rows] =
            row_dot(RowDotOperands {&staging.queries[row][0], &staging.keys[lane - chunk_rows][0]}, key_dimension);
    }
}

__device__ inline void accumulate_log_decays_since_chunk_start(float (&log_decays_of_value_head)[chunk_rows], const mist::DeltaRuleChunk chunk)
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

__device__ inline float decay_between_rows(const float (&log_decays_since_chunk_start)[chunk_rows], const std::uint32_t row, const std::uint32_t earlier_row)
{
    return expf(__fsub_rn(log_decays_since_chunk_start[row], log_decays_since_chunk_start[earlier_row]));
}

/// Stages the open chunk's residual weights of the group's value heads, the rows before the first new one: copies issued before the
/// barriers they would otherwise wait behind.
template <typename OpenChunkOfValueHeadInGroup>
__device__ inline void stage_open_chunk_residual_weights(
    ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunk chunk,
    const std::uint32_t value_heads_per_query_key_head,
    const OpenChunkOfValueHeadInGroup& open_chunk_of_value_head_in_group,
    const std::uint32_t coefficient_threads)
{
    constexpr std::uint32_t vectors_per_row = chunk_rows / floats_per_vector;
    const std::uint32_t vectors_per_value_head = chunk.first_new_row * vectors_per_row;

    for (std::uint32_t vector = threadIdx.x; threadIdx.x < coefficient_threads && vector < value_heads_per_query_key_head * vectors_per_value_head;
         vector += coefficient_threads) {
        const std::uint32_t value_head_in_group = vector / vectors_per_value_head;
        const std::uint32_t row = (vector % vectors_per_value_head) / vectors_per_row;
        const std::uint32_t first_weight = (vector % vectors_per_row) * floats_per_vector;

        __pipeline_memcpy_async(
            &staging.open_chunk_residual_weights[value_head_in_group][row][first_weight],
            &open_chunk_of_value_head_in_group(value_head_in_group).residual_weights[(static_cast<std::uint64_t>(row) * chunk_rows) + first_weight],
            sizeof(float4));
    }
}

struct ResidualWeightDestinations {
    float* token_residual_weights;
    std::uint64_t first_new_row_token_value_head;
    std::uint32_t value_head_count;
    float* open_chunk_residual_weights;
};

/// The lane's column of the new row of T = (I + KC)⁻¹, KC the staged key coefficients below the diagonal, when it is the chunk's
/// only new row: every earlier row is the open chunk's, so the forward substitution reads them from the staging in the order the
/// chunk's derivation does.
__device__ inline void derive_residual_weights_of_one_new_row(
    const float (&staged_key_coefficients)[chunk_rows][chunk_rows],
    const mist::DeltaRuleChunk chunk,
    const ResidualWeightDestinations destinations,
    const float (&staged_open_chunk_residual_weights)[chunk_rows][chunk_rows])
{
    const std::uint32_t column = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t row = chunk.first_new_row;

    if (column >= chunk_rows) {
        return;
    }

    float correction = 0.0F;

    for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
        correction = __fmaf_rn(staged_key_coefficients[row][earlier_row], staged_open_chunk_residual_weights[earlier_row][column], correction);
    }

    const float weight = __fsub_rn(row == column ? 1.0F : 0.0F, correction);

    destinations.token_residual_weights[(destinations.first_new_row_token_value_head * chunk_rows) + column] = weight;

    if (!mist::delta_rule_chunk_completes(chunk)) {
        destinations.open_chunk_residual_weights[(static_cast<std::uint64_t>(row) * chunk_rows) + column] = weight;
    }
}

/// The lane's column of T = (I + KC)⁻¹, KC the staged key coefficients below the diagonal, for the chunk's rows up to the last new one, by forward substitution with the earlier rows of the
/// column in ascending order: rows before the first new one from the open chunk, new rows written to their tokens and, while the chunk
/// stays open, to the open chunk.
__device__ inline void derive_residual_weights_of_new_rows(
    const float (&staged_key_coefficients)[chunk_rows][chunk_rows],
    const mist::DeltaRuleChunk chunk,
    const ResidualWeightDestinations destinations,
    const float (&staged_open_chunk_residual_weights)[chunk_rows][chunk_rows],
    const bool cache_open_chunk)
{
    const std::uint32_t column = threadIdx.x % mist::threads_per_warp;

    if (column >= chunk_rows) {
        return;
    }

    float weights[chunk_rows];

#pragma unroll
    for (std::uint32_t row = 0; row < chunk_rows; ++row) {
        if (row < chunk.first_new_row) {
            weights[row] = staged_open_chunk_residual_weights[row][column];
        } else if (row < chunk.row_end) {
            float correction = 0.0F;

#pragma unroll
            for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
                correction = __fmaf_rn(staged_key_coefficients[row][earlier_row], weights[earlier_row], correction);
            }

            weights[row] = __fsub_rn(row == column ? 1.0F : 0.0F, correction);

            const std::uint64_t token_value_head = destinations.first_new_row_token_value_head +
                                                   (static_cast<std::uint64_t>(row - chunk.first_new_row) * destinations.value_head_count);

            destinations.token_residual_weights[(token_value_head * chunk_rows) + column] = weights[row];

            if (cache_open_chunk) {
                destinations.open_chunk_residual_weights[(static_cast<std::uint64_t>(row) * chunk_rows) + column] = weights[row];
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
    float (&staged_key_coefficients)[chunk_rows])
{
    const std::uint32_t row = value_head_in_group_row.row;
    const float(&log_decays_since_chunk_start)[chunk_rows] = staging.log_decays_since_chunk_start[value_head_in_group_row.value_head_in_group];

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    if (lane >= chunk_rows) {
        return;
    }

    const std::uint64_t coefficient = (token_value_head * chunk_rows) + lane;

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

    if (row == chunk_rows - 1) {
        coefficients.decays_to_chunk_end[coefficient] = decay;
    }

    if (lane == 0) {
        coefficients.decays_since_chunk_start[token_value_head] = expf(log_decays_since_chunk_start[row]);
    }
}

/// Stages each group value head's log decays: the open chunk's sums since the chunk's start for earlier rows and, unless the caller
/// staged them, the new rows' own log decays and betas, which `accumulate_log_decays_since_chunk_start` then sums.
template <bool NewTokenGatesStagedByCaller, std::uint32_t CoefficientWarps, typename OpenChunkOfValueHeadInGroup, typename TokenGateOfValueHeadInGroupRow>
__device__ inline void stage_log_decays_and_betas(
    ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunk chunk,
    const std::uint32_t value_heads_per_query_key_head,
    const OpenChunkOfValueHeadInGroup& open_chunk_of_value_head_in_group,
    const TokenGateOfValueHeadInGroupRow& token_gate_of_value_head_in_group_row)
{
    constexpr std::uint32_t coefficient_threads = CoefficientWarps * mist::threads_per_warp;

    for (std::uint32_t head_row = threadIdx.x; threadIdx.x < coefficient_threads && head_row < value_heads_per_query_key_head * chunk_rows;
         head_row += coefficient_threads) {
        const std::uint32_t value_head_in_group = head_row / chunk_rows;
        const std::uint32_t row = head_row % chunk_rows;

        if (row < chunk.first_new_row) {
            staging.log_decays_since_chunk_start[value_head_in_group][row] =
                open_chunk_of_value_head_in_group(value_head_in_group).log_decays_since_chunk_start[row];
        } else if (!NewTokenGatesStagedByCaller && row < chunk.row_end) {
            const mist::DeltaRuleTokenGate gate = token_gate_of_value_head_in_group_row(value_head_in_group, row);

            staging.log_decays_since_chunk_start[value_head_in_group][row] = gate.log_decay;
            staging.token_betas[value_head_in_group][row] = gate.beta;
        }
    }
}

/// The group's value head a warp derives the residual weights of, the head numbered as the warp.
struct WarpValueHead {
    std::uint32_t value_head_in_group;
    bool derives_residual_weights;
};

/// Writes every new row's coefficients, one warp per row (per value head for a single new row), and derives each value head's
/// residual weights in the warp numbered as it.
template <std::uint32_t CoefficientWarps, bool DerivesOneNewRow, typename WriteRowCoefficientsOfValueHead, typename ResidualWeightDestinationsOf>
__device__ inline void write_coefficients_and_derive_residual_weights_of_group(
    ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunk chunk,
    const std::uint32_t value_heads_per_query_key_head,
    const WarpValueHead warp_value_head,
    const WriteRowCoefficientsOfValueHead& write_row_coefficients_of_value_head,
    const ResidualWeightDestinationsOf& residual_weight_destinations_of,
    const bool cache_open_chunk)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;

    if constexpr (DerivesOneNewRow) {
        if (warp_value_head.derives_residual_weights) {
            write_row_coefficients_of_value_head(warp_value_head.value_head_in_group, chunk.first_new_row);
            __syncwarp();
            derive_residual_weights_of_one_new_row(
                staging.key_coefficients[warp_value_head.value_head_in_group],
                chunk,
                residual_weight_destinations_of(warp_value_head.value_head_in_group),
                staging.open_chunk_residual_weights[warp_value_head.value_head_in_group]);
        }
    } else {
        for (std::uint32_t row = warp; warp < CoefficientWarps && row < chunk_rows; row += CoefficientWarps) {
            for (std::uint32_t value_head_in_group = 0; value_head_in_group < value_heads_per_query_key_head_capacity; ++value_head_in_group) {
                if (row >= chunk.first_new_row && row < chunk.row_end && value_head_in_group < value_heads_per_query_key_head) {
                    write_row_coefficients_of_value_head(value_head_in_group, row);
                }
            }
        }

        __syncthreads();

        if (warp_value_head.derives_residual_weights) {
            derive_residual_weights_of_new_rows(
                staging.key_coefficients[warp_value_head.value_head_in_group],
                chunk,
                residual_weight_destinations_of(warp_value_head.value_head_in_group),
                staging.open_chunk_residual_weights[warp_value_head.value_head_in_group],
                cache_open_chunk);
        }
    }
}

/// While the chunk stays open, caches its new rows' log decays and keys for the chunk's later rows.
template <std::uint32_t CoefficientWarps, typename OpenChunkOfValueHeadInGroup>
__device__ inline void cache_new_rows_in_open_chunk(
    const ChunkCoefficientStaging& staging,
    const mist::DeltaRuleChunk chunk,
    const std::uint32_t value_heads_per_query_key_head,
    const OpenChunkOfValueHeadInGroup& open_chunk_of_value_head_in_group,
    const OpenChunkKeyRows open_chunk_key_rows,
    const std::uint32_t key_dimension)
{
    constexpr std::uint32_t coefficient_threads = CoefficientWarps * mist::threads_per_warp;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;

    for (std::uint32_t head_row = threadIdx.x; threadIdx.x < coefficient_threads && head_row < value_heads_per_query_key_head * chunk_rows;
         head_row += coefficient_threads) {
        const std::uint32_t value_head_in_group = head_row / chunk_rows;
        const std::uint32_t row = head_row % chunk_rows;

        if (row >= chunk.first_new_row && row < chunk.row_end) {
            open_chunk_of_value_head_in_group(value_head_in_group).log_decays_since_chunk_start[row] =
                staging.log_decays_since_chunk_start[value_head_in_group][row];
        }
    }

    for (std::uint32_t row = warp; warp < CoefficientWarps && row < chunk_rows; row += CoefficientWarps) {
        for (std::uint32_t column = threadIdx.x % mist::threads_per_warp; row >= chunk.first_new_row && row < chunk.row_end && column < key_dimension;
             column += mist::threads_per_warp) {
            open_chunk_key_rows.rows[(static_cast<std::uint64_t>(row) * key_dimension) + column] = staging.keys[row][column];
        }
    }
}

template <bool NewTokenGatesStagedByCaller, std::uint32_t CoefficientWarps, bool DerivesOneNewRow>
__device__ inline void normalize_and_derive_chunk_coefficients_of_query_key_head(
    ChunkCoefficientStaging& staging,
    const __nv_bfloat16* const input_rows,
    const mist::InputTokenRowColumnCount input_token_row_column_count,
    const mist::FirstInputColumn first_query_column,
    const mist::FirstKeyColumn first_key_column,
    const mist::Epsilon epsilon,
    const mist::NormalizedRowScale query_scale,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::DeltaRuleSequence& sequence,
    const mist::DeltaRuleChunk chunk,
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
    const std::uint32_t query_key_head,
    const mist::QueryKeyHeadCount query_key_head_count,
    const bool cache_open_chunk)
{
    const CoefficientHead head {query_key_head, query_key_head_count.value, key_dimension.value};
    const std::uint32_t value_heads_per_query_key_head = value_head_count.value / query_key_head_count.value;

    if (value_heads_per_query_key_head > value_heads_per_query_key_head_capacity) {
        __trap();
    }

    const std::uint64_t first_group_value_head = static_cast<std::uint64_t>(head.query_key_head) * value_heads_per_query_key_head;
    const std::uint64_t sequence_fragments =
        static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const OpenChunkKeyRows open_chunk_key_rows {
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + head.query_key_head]};
    constexpr std::uint32_t coefficient_threads = CoefficientWarps * mist::threads_per_warp;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const auto row_token_of = [&](const std::uint32_t row) {
        return static_cast<std::uint64_t>(chunk.first_new_token) + row - chunk.first_new_row;
    };
    const auto open_chunk_of_value_head_in_group = [&](const std::uint32_t value_head_in_group) {
        return mist::delta_rule_open_chunk_rows(
            open_chunk_row_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + first_group_value_head + value_head_in_group],
            value_dimension);
    };

    stage_open_chunk_residual_weights(staging, chunk, value_heads_per_query_key_head, open_chunk_of_value_head_in_group, coefficient_threads);
    __pipeline_commit();
    stage_log_decays_and_betas<NewTokenGatesStagedByCaller, CoefficientWarps>(
        staging,
        chunk,
        value_heads_per_query_key_head,
        open_chunk_of_value_head_in_group,
        [&](const std::uint32_t value_head_in_group, const std::uint32_t row) {
            return token_gates[(row_token_of(row) * value_head_count.value) + first_group_value_head + value_head_in_group];
        });

    for (std::uint32_t row = warp; warp < CoefficientWarps && row < chunk.row_end; row += CoefficientWarps) {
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

    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    for (std::uint32_t row = warp; warp < CoefficientWarps && row < chunk_rows; row += CoefficientWarps) {
        if (row >= chunk.first_new_row && row < chunk.row_end) {
            dot_row_with_chunk_keys(staging, key_dimension.value, row);
        }
    }

    if (threadIdx.x < value_heads_per_query_key_head) {
        accumulate_log_decays_since_chunk_start(staging.log_decays_since_chunk_start[threadIdx.x], chunk);
    }

    __syncthreads();
    write_coefficients_and_derive_residual_weights_of_group<CoefficientWarps, DerivesOneNewRow>(
        staging,
        chunk,
        value_heads_per_query_key_head,
        WarpValueHead {warp, warp < value_heads_per_query_key_head_capacity && warp < value_heads_per_query_key_head},
        [&](const std::uint32_t value_head_in_group, const std::uint32_t row) {
            write_row_coefficients(
                staging,
                mist::DeltaRuleChunkCoefficients {residual_weights, query_coefficients, decays_to_chunk_end, decays_since_chunk_start},
                ValueHeadInGroupChunkRow {value_head_in_group, row},
                (row_token_of(row) * value_head_count.value) + first_group_value_head + value_head_in_group,
                staging.key_coefficients[value_head_in_group][row]);
        },
        [&](const std::uint32_t value_head_in_group) {
            return ResidualWeightDestinations {
                residual_weights,
                (static_cast<std::uint64_t>(chunk.first_new_token) * value_head_count.value) + first_group_value_head + value_head_in_group,
                value_head_count.value,
                open_chunk_of_value_head_in_group(value_head_in_group).residual_weights,
            };
        },
        cache_open_chunk);
    __syncthreads();

    if (cache_open_chunk) {
        cache_new_rows_in_open_chunk<CoefficientWarps>(
            staging, chunk, value_heads_per_query_key_head, open_chunk_of_value_head_in_group, open_chunk_key_rows, key_dimension.value);
    }
}

}

#endif
