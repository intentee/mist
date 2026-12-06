#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_column_parts.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"

namespace {

constexpr std::uint32_t chunk_tokens = mist::tokens_per_delta_rule_chunk;
constexpr std::uint32_t rows_before_final_row_of_chunk = chunk_tokens - 1;
constexpr std::uint32_t bf16_per_word = sizeof(unsigned int) / sizeof(__nv_bfloat16);
constexpr std::uint32_t bf16_per_word_pair = sizeof(uint2) / sizeof(__nv_bfloat16);
constexpr std::uint32_t word_pairs_per_part = mist::delta_rule_part_rows / bf16_per_word_pair;
constexpr std::uint32_t key_projection = 0;
constexpr std::uint32_t query_projection = 1;
constexpr std::uint32_t projection_count = 2;

using EarlierRowScalars = float[rows_before_final_row_of_chunk];
using PackedPartRows = uint2[word_pairs_per_part];

struct HeadEntriesSource {
    const __nv_bfloat16* entries;
    std::uint32_t key_dimension;
};

__device__ void load_packed_part_rows(const HeadEntriesSource source, const std::uint32_t part, PackedPartRows& packed_rows)
{
    const std::uint32_t first_row = part * mist::delta_rule_part_rows;

#pragma unroll
    for (std::uint32_t word_pair = 0; word_pair < word_pairs_per_part; ++word_pair) {
        const std::uint32_t word_pair_first_row = first_row + (word_pair * bf16_per_word_pair);
        uint2 words = make_uint2(0U, 0U);

        if (word_pair_first_row < source.key_dimension) {
            std::memcpy(&words, __builtin_assume_aligned(&source.entries[word_pair_first_row], sizeof(uint2)), sizeof(uint2));
        }

        packed_rows[word_pair] = words;
    }
}

__device__ void unpack_part_rows(const PackedPartRows& packed_rows, mist::DeltaRulePartRows& elements)
{
#pragma unroll
    for (std::size_t word_pair = 0; word_pair < word_pairs_per_part; ++word_pair) {
        mist::unpack_bf16_pair(packed_rows[word_pair].x, &elements[word_pair * bf16_per_word_pair]);
        mist::unpack_bf16_pair(packed_rows[word_pair].y, &elements[(word_pair * bf16_per_word_pair) + bf16_per_word]);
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
    const std::uint64_t token_value_head = (static_cast<std::uint64_t>(sequence.first_token) * value_head_count) + value_head;
    const std::uint64_t query_key_head_first_entry =
        ((static_cast<std::uint64_t>(sequence.first_token) * query_key_head_count.value) + query_key_head) * key_dimension.value;
    float* const column_state =
        &value_head_fragments.elements[sequence_fragments + first_value_head_fragment.value + value_head]
                                      [static_cast<std::uint64_t>(column_part.column) * key_dimension.value];
    const mist::DeltaRuleOpenChunkRows open_chunk = mist::delta_rule_open_chunk_rows(
        value_head_fragments.elements[sequence_fragments + first_open_chunk_rows_fragment.value + value_head], value_dimension);
    const __nv_bfloat16* const cached_keys =
        open_chunk_key_fragments.elements[sequence_fragments + first_open_chunk_keys_fragment.value + query_key_head];
    const float* const row_key_coefficients = &key_coefficients.elements[token_value_head * chunk_tokens];
    const float* const row_query_coefficients = &query_coefficients.elements[token_value_head * chunk_tokens];
    const __nv_bfloat16 bf16_value = values.elements
        [(static_cast<std::uint64_t>(sequence.first_token) * value_token_row_column_count.value) + first_value_column.value +
         (static_cast<std::uint64_t>(value_head) * value_dimension.value) + column_part.column];
    const float beta = token_gates[token_value_head].beta;
    const float decay = decays_since_chunk_start.elements[token_value_head];
    const float row_query_coefficient = row_query_coefficients[row];
    mist::DeltaRulePartRows state;
    PackedPartRows packed_key_rows;
    PackedPartRows packed_query_rows;
    EarlierRowScalars earlier_deltas;
    EarlierRowScalars earlier_key_coefficients;
    EarlierRowScalars earlier_query_coefficients;

    mist::load_delta_rule_part_state(column_state, column_part, key_dimension.value, state);
    load_packed_part_rows(HeadEntriesSource {&keys.elements[query_key_head_first_entry], key_dimension.value}, column_part.part, packed_key_rows);
    load_packed_part_rows(HeadEntriesSource {&queries.elements[query_key_head_first_entry], key_dimension.value}, column_part.part, packed_query_rows);

#pragma unroll
    for (std::uint32_t earlier_row = 0; earlier_row < rows_before_final_row_of_chunk; ++earlier_row) {
        const bool row_is_earlier = earlier_row < row;

        earlier_deltas[earlier_row] =
            row_is_earlier ? open_chunk.deltas[(static_cast<std::uint64_t>(earlier_row) * value_dimension.value) + column_part.column] : 0.0F;
        earlier_key_coefficients[earlier_row] = row_is_earlier ? row_key_coefficients[earlier_row] : 0.0F;
        earlier_query_coefficients[earlier_row] = row_is_earlier ? row_query_coefficients[earlier_row] : 0.0F;
    }

    mist::DeltaRulePartRows key_and_query_rows[projection_count];
    float projections[projection_count];

    unpack_part_rows(packed_key_rows, key_and_query_rows[key_projection]);
    unpack_part_rows(packed_query_rows, key_and_query_rows[query_projection]);
    mist::project_delta_rule_part_state(
        state,
        [&](const std::uint32_t projection, const std::uint32_t pair) {
            const std::uint32_t even_part_row = 2 * pair;

            return mist::DeltaRulePartRowPair {key_and_query_rows[projection][even_part_row], key_and_query_rows[projection][even_part_row + 1]};
        },
        projections);
    mist::sum_delta_rule_column_parts_of_projections(projections, column_part);

    float delta = mist::delta_rule_scaled_value_residual(beta, __bfloat162float(bf16_value), decay, projections[key_projection]);
    float output = mist::delta_rule_output_of_chunk_start_state(decay, projections[query_projection]);

#pragma unroll
    for (std::uint32_t earlier_row = 0; earlier_row < rows_before_final_row_of_chunk; ++earlier_row) {
        if (earlier_row < row) {
            delta = mist::delta_rule_forward_substitution_step(delta, earlier_key_coefficients[earlier_row], earlier_deltas[earlier_row]);
            output = mist::delta_rule_output_with_chunk_row_term(output, earlier_query_coefficients[earlier_row], earlier_deltas[earlier_row]);
        }
    }

    output = mist::delta_rule_output_with_chunk_row_term(output, row_query_coefficient, delta);

    if (column_part.part == 0) {
        outputs[(token_value_head * value_dimension.value) + column_part.column] = __float2bfloat16_rn(output);

        if (row < rows_before_final_row_of_chunk) {
            open_chunk.deltas[(static_cast<std::uint64_t>(row) * value_dimension.value) + column_part.column] = delta;
        }
    }

    if (row < rows_before_final_row_of_chunk) {
        return;
    }

    const float* const row_decays_to_chunk_end = &decays_to_chunk_end.elements[token_value_head * chunk_tokens];
    PackedPartRows packed_earlier_row_keys[rows_before_final_row_of_chunk];

#pragma unroll
    for (std::uint32_t earlier_row = 0; earlier_row < rows_before_final_row_of_chunk; ++earlier_row) {
        load_packed_part_rows(
            HeadEntriesSource {&cached_keys[static_cast<std::uint64_t>(earlier_row) * key_dimension.value], key_dimension.value},
            column_part.part,
            packed_earlier_row_keys[earlier_row]);
    }

    mist::decay_delta_rule_state(state, decay);

#pragma unroll
    for (std::uint32_t earlier_row = 0; earlier_row < rows_before_final_row_of_chunk; ++earlier_row) {
        mist::DeltaRulePartRows earlier_keys;

        unpack_part_rows(packed_earlier_row_keys[earlier_row], earlier_keys);
        mist::add_chunk_row_to_delta_rule_state(state, earlier_keys, row_decays_to_chunk_end[earlier_row], earlier_deltas[earlier_row]);
    }

    mist::add_chunk_row_to_delta_rule_state(state, key_and_query_rows[key_projection], row_decays_to_chunk_end[rows_before_final_row_of_chunk], delta);
    mist::store_delta_rule_part_state(state, column_part, key_dimension.value, column_state);
}
