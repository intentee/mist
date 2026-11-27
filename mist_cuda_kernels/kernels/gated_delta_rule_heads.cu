#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr unsigned int max_threads_per_block = 1024;
constexpr unsigned int column_part_rows = MIST_DELTA_RULE_COLUMN_PART_ROWS;
constexpr double pytorch_softplus_threshold = 20.0;

struct TokenGates {
    float decay;
    float beta;
};

struct ColumnPart {
    std::uint32_t column;
    std::uint32_t part;
    std::uint32_t parts_per_column;
};

using ColumnPartState = float[column_part_rows];
using TokenRows = float[max_threads_per_block];

struct TokenKeysAndQueries {
    TokenRows keys;
    TokenRows queries;
};

using BufferedTokenKeysAndQueries = TokenKeysAndQueries[2];

__device__ double softplus(const double value)
{
    return value > pytorch_softplus_threshold ? value : log1p(exp(value));
}

__device__ double widened(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
}

__device__ TokenGates token_gates(
    const __nv_bfloat16 decay_input,
    const __nv_bfloat16 beta_input,
    const mist::DecayRate decay_rate,
    const mist::DtBias dt_bias)
{
    return TokenGates {
        __double2float_rn(
            exp(__dmul_rn(-decay_rate.value, softplus(__dadd_rn(widened(decay_input), dt_bias.value))))),
        __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened(beta_input))))),
    };
}

__device__ float column_part_sum(float part_sum, const ColumnPart column_part)
{
    for (unsigned int lane_offset = column_part.parts_per_column / 2; lane_offset > 0; lane_offset /= 2) {
        part_sum = __fadd_rn(
            part_sum,
            __shfl_xor_sync(mist::full_warp_mask, part_sum, static_cast<int>(lane_offset)));
    }

    return part_sum;
}

__device__ std::uint32_t part_row_index(const ColumnPart column_part, const unsigned int part_row)
{
    return column_part.part + (part_row * column_part.parts_per_column);
}

__device__ void zero_padded_rows(
    BufferedTokenKeysAndQueries& buffers,
    const mist::KeyDimension key_dimension,
    const ColumnPart column_part)
{
    const std::uint32_t padded_row_count = column_part.parts_per_column * column_part_rows;

    for (std::uint32_t row = key_dimension.value + threadIdx.x; row < padded_row_count; row += blockDim.x) {
        for (TokenKeysAndQueries& buffer : buffers) {
            buffer.keys[row] = 0.0F;
            buffer.queries[row] = 0.0F;
        }
    }
}

__device__ void load_column_part(
    ColumnPartState& column_state,
    const float* const state,
    const mist::KeyDimension key_dimension,
    const std::uint32_t value_dimension,
    const ColumnPart column_part)
{
#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        column_state[part_row] = row < key_dimension.value
                                     ? state[(static_cast<std::uint64_t>(row) * value_dimension) + column_part.column]
                                     : 0.0F;
    }
}

__device__ void store_column_part(
    const ColumnPartState& column_state,
    float* const state,
    const mist::KeyDimension key_dimension,
    const std::uint32_t value_dimension,
    const ColumnPart column_part)
{
#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        if (row < key_dimension.value) {
            state[(static_cast<std::uint64_t>(row) * value_dimension) + column_part.column] = column_state[part_row];
        }
    }
}

__device__ float advanced_column_part(
    ColumnPartState& column_state,
    const TokenGates gates,
    const float value,
    const TokenKeysAndQueries& token,
    const ColumnPart column_part)
{
    float remembered_part = 0.0F;

#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        column_state[part_row] = __fmul_rn(column_state[part_row], gates.decay);
        remembered_part =
            __fmaf_rn(column_state[part_row], token.keys[part_row_index(column_part, part_row)], remembered_part);
    }

    const float delta = __fmul_rn(__fsub_rn(value, column_part_sum(remembered_part, column_part)), gates.beta);
    float output_part = 0.0F;

#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        column_state[part_row] = __fmaf_rn(token.keys[row], delta, column_state[part_row]);
        output_part = __fmaf_rn(column_state[part_row], token.queries[row], output_part);
    }

    return column_part_sum(output_part, column_part);
}

}

extern "C" __global__ void __launch_bounds__(max_threads_per_block) gated_delta_rule_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::ALogs<const double> a_logs,
    const mist::DtBiases<const double> dt_biases,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceStateSlots<const std::uint32_t> sequence_state_slots,
    const mist::TokenCount token_count,
    const mist::StateSlotCount state_slot_count,
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    float* const states,
    __nv_bfloat16* const outputs)
{
    __shared__ TokenGates chunk_gates[max_threads_per_block];
    __shared__ BufferedTokenKeysAndQueries token_buffers;

    const std::uint32_t parts_per_column = (key_dimension.value + column_part_rows - 1) / column_part_rows;
    const std::uint32_t block_column_count = blockDim.x / parts_per_column;
    const std::uint32_t column_block_count = value_dimension.value / block_column_count;
    const std::uint32_t value_head_count = gridDim.y / column_block_count;
    const std::uint32_t head = blockIdx.y / column_block_count;
    const ColumnPart column_part {
        ((blockIdx.y % column_block_count) * block_column_count) + (threadIdx.x / parts_per_column),
        threadIdx.x % parts_per_column,
        parts_per_column};
    const std::uint32_t query_key_head = head / (value_head_count / query_key_head_count.value);
    const std::uint32_t first_token = sequence_token_starts.elements[blockIdx.x];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[blockIdx.x];
    const std::uint32_t state_slot = sequence_state_slots.elements[blockIdx.x];

    if (state_slot >= state_slot_count.value || first_token > token_count.value ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    float* const state = states + (((static_cast<std::uint64_t>(state_slot) * value_head_count) + head) *
                                      key_dimension.value * value_dimension.value);
    const mist::DecayRate decay_rate {exp(a_logs.elements[head])};
    const mist::DtBias dt_bias {dt_biases.elements[head]};
    ColumnPartState column_state;

    zero_padded_rows(token_buffers, key_dimension, column_part);
    load_column_part(column_state, state, key_dimension, value_dimension.value, column_part);

    for (std::uint32_t chunk_start = 0; chunk_start < sequence_token_count; chunk_start += blockDim.x) {
        const std::uint32_t chunk_token_count = min(sequence_token_count - chunk_start, blockDim.x);

        if (threadIdx.x < chunk_token_count) {
            const std::uint64_t head_index =
                (static_cast<std::uint64_t>(first_token + chunk_start + threadIdx.x) * value_head_count) + head;

            chunk_gates[threadIdx.x] = token_gates(
                decay_inputs.elements[head_index],
                beta_inputs.elements[head_index],
                decay_rate,
                dt_bias);
        }

        for (std::uint32_t chunk_token = 0; chunk_token < chunk_token_count; ++chunk_token) {
            const std::uint32_t buffer = chunk_token % 2;
            const std::uint64_t token = first_token + chunk_start + chunk_token;
            const std::uint64_t head_index = (token * value_head_count) + head;
            const std::uint64_t query_key_offset =
                ((token * query_key_head_count.value) + query_key_head) * key_dimension.value;

            for (std::uint32_t row = threadIdx.x; row < key_dimension.value; row += blockDim.x) {
                token_buffers[buffer].keys[row] = __bfloat162float(keys.elements[query_key_offset + row]);
                token_buffers[buffer].queries[row] = __bfloat162float(queries.elements[query_key_offset + row]);
            }

            __syncthreads();

            const float output = advanced_column_part(
                column_state,
                chunk_gates[chunk_token],
                __bfloat162float(values.elements[(head_index * value_dimension.value) + column_part.column]),
                token_buffers[buffer],
                column_part);

            if (column_part.part == 0) {
                outputs[(head_index * value_dimension.value) + column_part.column] = __float2bfloat16_rn(output);
            }
        }

        __syncthreads();
    }

    store_column_part(column_state, state, key_dimension, value_dimension.value, column_part);
}
