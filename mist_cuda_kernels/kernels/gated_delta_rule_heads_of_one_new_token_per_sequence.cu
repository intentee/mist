#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_column_parts.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"

namespace {

constexpr std::uint32_t chunk_tokens = mist::tokens_per_delta_rule_chunk;

struct HeadRowSource {
    const __nv_bfloat16* row;
    std::uint32_t key_dimension;
};

__device__ void load_part_rows(const HeadRowSource source, const std::uint32_t part, mist::DeltaRulePartRows& elements)
{
    const std::uint32_t first_row = part * mist::delta_rule_part_rows;

    if (source.key_dimension % mist::delta_rule_part_rows == 0) {
        mist::unpack_bf16_vector(mist::loaded_bf16_vector(&source.row[first_row]), &elements[0]);
        mist::unpack_bf16_vector(mist::loaded_bf16_vector(&source.row[first_row + mist::bf16_per_vector]), &elements[mist::bf16_per_vector]);
    } else {
#pragma unroll
        for (std::uint32_t part_row = 0; part_row < mist::delta_rule_part_rows; ++part_row) {
            elements[part_row] =
                first_row + part_row < source.key_dimension ? __bfloat162float(source.row[first_row + part_row]) : 0.0F;
        }
    }
}

}

extern "C" __global__ void __launch_bounds__(mist::delta_rule_max_threads_per_block) gated_delta_rule_heads_of_one_new_token_per_sequence(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::ValueTokenRowColumnCount value_token_row_column_count,
    const mist::FirstValueColumn first_value_column,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::KeyCoefficients<const float> key_coefficients,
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
    __nv_bfloat16* const outputs)
{
    cudaGridDependencySynchronize();

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence(
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_positions,
        token_count,
        sequence_slot_count,
        blockIdx.x);

    if (sequence.token_count != 1) {
        __trap();
    }

    const std::uint32_t parts_per_column = (key_dimension.value + mist::delta_rule_part_rows - 1) / mist::delta_rule_part_rows;
    const std::uint32_t block_column_count = blockDim.x / parts_per_column;
    const std::uint32_t column_block_count = value_dimension.value / block_column_count;
    const std::uint32_t value_head_count = gridDim.y / column_block_count;
    const std::uint32_t value_head = blockIdx.y / column_block_count;
    const mist::DeltaRuleColumnPart column_part {
        threadIdx.x / parts_per_column,
        ((blockIdx.y % column_block_count) * block_column_count) + (threadIdx.x / parts_per_column),
        threadIdx.x % parts_per_column,
        parts_per_column};
    const std::uint32_t query_key_head = value_head / (value_head_count / query_key_head_count.value);
    const std::uint64_t sequence_fragments =
        static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value;
    const std::uint32_t row = sequence.first_token_chunk_row;
    const std::uint64_t token_head = (static_cast<std::uint64_t>(sequence.first_token) * value_head_count) + value_head;
    const std::uint64_t query_key_row =
        ((static_cast<std::uint64_t>(sequence.first_token) * query_key_head_count.value) + query_key_head) * key_dimension.value;
    float* const column_state =
        &value_head_fragments.elements[sequence_fragments + first_value_head_fragment.value + value_head]
                                      [static_cast<std::uint64_t>(column_part.column) * key_dimension.value];
    const mist::DeltaRuleOpenChunkRows open_chunk = mist::delta_rule_open_chunk_rows(
        value_head_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head], value_dimension);
    const __nv_bfloat16* const cached_keys =
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + query_key_head];
    const float* const row_key_coefficients = &key_coefficients.elements[token_head * chunk_tokens];
    const float* const row_query_coefficients = &query_coefficients.elements[token_head * chunk_tokens];
    mist::DeltaRulePartRows state;
    mist::DeltaRulePartRows key_rows;
    mist::DeltaRulePartRows query_rows;

    mist::load_delta_rule_part_state(column_state, column_part, key_dimension.value, state);
    load_part_rows(HeadRowSource {&keys.elements[query_key_row], key_dimension.value}, column_part.part, key_rows);
    load_part_rows(HeadRowSource {&queries.elements[query_key_row], key_dimension.value}, column_part.part, query_rows);

    const float key_projection =
        mist::sum_delta_rule_column_parts(mist::delta_rule_partial_state_projection(state, key_rows), column_part);
    const float query_projection =
        mist::sum_delta_rule_column_parts(mist::delta_rule_partial_state_projection(state, query_rows), column_part);
    const float decay = decays_since_chunk_start.elements[token_head];
    float delta = mist::delta_rule_scaled_value_residual(
        token_gates[token_head].beta,
        __bfloat162float(values.elements
                             [(static_cast<std::uint64_t>(sequence.first_token) * value_token_row_column_count.value) +
                              first_value_column.value + (static_cast<std::uint64_t>(value_head) * value_dimension.value) +
                              column_part.column]),
        decay,
        key_projection);
    float output = mist::delta_rule_output_of_chunk_start_state(decay, query_projection);

    for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
        const float earlier_delta =
            open_chunk.deltas[(static_cast<std::uint64_t>(earlier_row) * value_dimension.value) + column_part.column];

        delta = mist::delta_rule_forward_substitution_step(delta, row_key_coefficients[earlier_row], earlier_delta);
        output = mist::delta_rule_output_with_chunk_row_term(output, row_query_coefficients[earlier_row], earlier_delta);
    }

    output = mist::delta_rule_output_with_chunk_row_term(output, row_query_coefficients[row], delta);

    if (column_part.part == 0) {
        outputs[(token_head * value_dimension.value) + column_part.column] = __float2bfloat16_rn(output);

        if (row + 1 < chunk_tokens) {
            open_chunk.deltas[(static_cast<std::uint64_t>(row) * value_dimension.value) + column_part.column] = delta;
        }
    }

    if (row + 1 < chunk_tokens) {
        return;
    }

    const float* const row_decays_to_chunk_end = &decays_to_chunk_end.elements[token_head * chunk_tokens];

    mist::decay_delta_rule_state(state, decay);

    for (std::uint32_t earlier_row = 0; earlier_row < row; ++earlier_row) {
        mist::DeltaRulePartRows earlier_keys;

        load_part_rows(
            HeadRowSource {&cached_keys[static_cast<std::uint64_t>(earlier_row) * key_dimension.value], key_dimension.value},
            column_part.part,
            earlier_keys);
        mist::add_chunk_row_to_delta_rule_state(
            state,
            earlier_keys,
            row_decays_to_chunk_end[earlier_row],
            open_chunk.deltas[(static_cast<std::uint64_t>(earlier_row) * value_dimension.value) + column_part.column]);
    }

    mist::add_chunk_row_to_delta_rule_state(state, key_rows, row_decays_to_chunk_end[row], delta);
    mist::store_delta_rule_part_state(state, column_part, key_dimension.value, column_state);
}
