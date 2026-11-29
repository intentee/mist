#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr unsigned int column_part_rows = MIST_DELTA_RULE_COLUMN_PART_ROWS;
constexpr std::uint32_t block_columns = MIST_DELTA_RULE_BLOCK_COLUMNS;
constexpr std::uint32_t staged_state_max_key_dimension = MIST_DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION;
constexpr unsigned int launch_bounds_max_threads_per_block =
    block_columns * ((staged_state_max_key_dimension + column_part_rows - 1) / column_part_rows);
constexpr std::uint32_t shared_memory_banks = 32;
constexpr std::uint32_t columns_per_warp_at_staged_state_max_key_dimension =
    mist::threads_per_warp / (staged_state_max_key_dimension / column_part_rows);
constexpr std::uint32_t staged_column_padding = shared_memory_banks / columns_per_warp_at_staged_state_max_key_dimension;
constexpr std::uint32_t staged_state_floats = block_columns * (staged_state_max_key_dimension + staged_column_padding);
constexpr std::uint32_t floats_per_vector = sizeof(float4) / sizeof(float);

using StagedBlockState = float[staged_state_floats];
struct ColumnPart {
    std::uint32_t column;
    std::uint32_t part;
    std::uint32_t parts_per_column;
};

using ColumnPartState = float[column_part_rows];
using TokenRows = float[staged_state_max_key_dimension];

struct TokenKeyAndQuery {
    TokenRows key;
    TokenRows query;
};

using StagedTokenKeyAndQuery = TokenKeyAndQuery[2];

struct ThreadTokenInputs {
    __nv_bfloat16 key;
    __nv_bfloat16 query;
    mist::DeltaRuleTokenGate gate;
    __nv_bfloat16 value;
};

__device__ float column_sum(float part_sum, const ColumnPart column_part)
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

__device__ void zero_padding_rows(
    StagedTokenKeyAndQuery& buffers,
    const mist::KeyDimension key_dimension,
    const ColumnPart column_part)
{
    const std::uint32_t padded_row_count = column_part.parts_per_column * column_part_rows;

    for (std::uint32_t row = key_dimension.value + threadIdx.x; row < padded_row_count; row += blockDim.x) {
        for (TokenKeyAndQuery& buffer : buffers) {
            buffer.key[row] = 0.0F;
            buffer.query[row] = 0.0F;
        }
    }
}

struct BlockStateStaging {
    float* block_state;
    std::uint32_t block_state_floats;
    std::uint32_t key_dimension;
    std::uint32_t staged_column_stride;
};

__device__ void stage_block_state(const BlockStateStaging staging, StagedBlockState& staged_state)
{
    for (std::uint32_t element = threadIdx.x * floats_per_vector; element < staging.block_state_floats;
         element += blockDim.x * floats_per_vector) {
        float4 values;

        std::memcpy(&values, __builtin_assume_aligned(staging.block_state + element, sizeof(float4)), sizeof(float4));

        float* const staged =
            &staged_state[((element / staging.key_dimension) * staging.staged_column_stride) + (element % staging.key_dimension)];

        staged[0] = values.x;
        staged[1] = values.y;
        staged[2] = values.z;
        staged[3] = values.w;
    }
}

__device__ void write_back_block_state(const BlockStateStaging staging, const StagedBlockState& staged_state)
{
    for (std::uint32_t element = threadIdx.x * floats_per_vector; element < staging.block_state_floats;
         element += blockDim.x * floats_per_vector) {
        const float* const staged =
            &staged_state[((element / staging.key_dimension) * staging.staged_column_stride) + (element % staging.key_dimension)];

        const float4 values = make_float4(staged[0], staged[1], staged[2], staged[3]);

        std::memcpy(__builtin_assume_aligned(staging.block_state + element, sizeof(float4)), &values, sizeof(float4));
    }
}

__device__ void load_column_part(
    ColumnPartState& column_state,
    const float* const staged_column,
    const mist::KeyDimension key_dimension,
    const ColumnPart column_part)
{
#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        column_state[part_row] = row < key_dimension.value ? staged_column[row] : 0.0F;
    }
}

__device__ void store_column_part(
    const ColumnPartState& column_state,
    float* const staged_column,
    const mist::KeyDimension key_dimension,
    const ColumnPart column_part)
{
#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        if (row < key_dimension.value) {
            staged_column[row] = column_state[part_row];
        }
    }
}

__device__ float advance_column_part_and_read_output(
    ColumnPartState& column_state,
    const mist::DeltaRuleTokenGate gates,
    const float value,
    const TokenKeyAndQuery& token_key_and_query,
    const ColumnPart column_part)
{
    float remembered_part = 0.0F;

#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        column_state[part_row] = __fmul_rn(column_state[part_row], gates.decay);
        remembered_part =
            __fmaf_rn(column_state[part_row], token_key_and_query.key[part_row_index(column_part, part_row)], remembered_part);
    }

    const float delta = __fmul_rn(__fsub_rn(value, column_sum(remembered_part, column_part)), gates.beta);
    float output_part = 0.0F;

#pragma unroll
    for (unsigned int part_row = 0; part_row < column_part_rows; ++part_row) {
        const std::uint32_t row = part_row_index(column_part, part_row);

        column_state[part_row] = __fmaf_rn(token_key_and_query.key[row], delta, column_state[part_row]);
        output_part = __fmaf_rn(column_state[part_row], token_key_and_query.query[row], output_part);
    }

    return column_sum(output_part, column_part);
}

}

extern "C" __global__ void __launch_bounds__(launch_bounds_max_threads_per_block) gated_delta_rule_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::ValueTokenRowColumnCount value_token_row_column_count,
    const mist::FirstValueColumn first_value_column,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    const mist::ValueDimension value_dimension,
    const mist::RecurrentStateFragments<float* const> recurrent_state_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment first_head_fragment,
    __nv_bfloat16* const outputs)
{
    cudaGridDependencySynchronize();

    __shared__ StagedTokenKeyAndQuery token_buffers;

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
    const std::uint32_t sequence_slot = sequence_slots.elements[blockIdx.x];

    if (sequence_slot >= sequence_slot_count.value || first_token > token_count.value || sequence_token_count == 0 ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    float* const state = recurrent_state_fragments.elements
        [(static_cast<std::uint64_t>(sequence_slot) * fragments_per_sequence_slot.value) + first_head_fragment.value +
         head];
    ColumnPartState column_state;
    __shared__ __align__(16) StagedBlockState staged_state;
    const std::uint32_t block_column = threadIdx.x / parts_per_column;
    const BlockStateStaging block_state_staging {
        state + (static_cast<std::uint64_t>(column_part.column - block_column) * key_dimension.value),
        block_column_count * key_dimension.value,
        key_dimension.value,
        key_dimension.value + staged_column_padding,
    };
    float* const staged_column = &staged_state[static_cast<std::size_t>(block_column) * block_state_staging.staged_column_stride];

    stage_block_state(block_state_staging, staged_state);
    zero_padding_rows(token_buffers, key_dimension, column_part);
    __syncthreads();
    load_column_part(column_state, staged_column, key_dimension, column_part);

    const auto load_thread_token_inputs = [&](const std::uint32_t token_index_within_sequence) {
        const std::uint64_t token = first_token + token_index_within_sequence;
        const std::uint64_t head_index = (token * value_head_count) + head;
        const std::uint64_t query_key_offset = ((token * query_key_head_count.value) + query_key_head) * key_dimension.value;
        const bool thread_row_is_within_key_dimension = threadIdx.x < key_dimension.value;

        return ThreadTokenInputs {
            thread_row_is_within_key_dimension ? keys.elements[query_key_offset + threadIdx.x] : __float2bfloat16_rn(0.0F),
            thread_row_is_within_key_dimension ? queries.elements[query_key_offset + threadIdx.x] : __float2bfloat16_rn(0.0F),
            token_gates[head_index],
            values.elements
                [(token * value_token_row_column_count.value) + first_value_column.value +
                 (static_cast<std::uint64_t>(head) * value_dimension.value) + column_part.column],
        };
    };

    ThreadTokenInputs following_token_inputs = load_thread_token_inputs(0);

    for (std::uint32_t sequence_token = 0; sequence_token < sequence_token_count; ++sequence_token) {
        const std::uint32_t buffer = sequence_token % 2;
        const ThreadTokenInputs current_token_inputs = following_token_inputs;
        const std::uint64_t head_index = ((first_token + static_cast<std::uint64_t>(sequence_token)) * value_head_count) + head;

        if (threadIdx.x < key_dimension.value) {
            token_buffers[buffer].key[threadIdx.x] = __bfloat162float(current_token_inputs.key);
            token_buffers[buffer].query[threadIdx.x] = __bfloat162float(current_token_inputs.query);
        }

        if (sequence_token + 1 < sequence_token_count) {
            following_token_inputs = load_thread_token_inputs(sequence_token + 1);
        }

        __syncthreads();

        const float output = advance_column_part_and_read_output(
            column_state,
            current_token_inputs.gate,
            __bfloat162float(current_token_inputs.value),
            token_buffers[buffer],
            column_part);

        if (column_part.part == 0) {
            outputs[(head_index * value_dimension.value) + column_part.column] = __float2bfloat16_rn(output);
        }
    }

    store_column_part(column_state, staged_column, key_dimension, column_part);
    __syncthreads();
    write_back_block_state(block_state_staging, staged_state);
}
