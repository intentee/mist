#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "delta_rule_chunks.cuh"
#include "delta_rule_tensor_core_chunk.cuh"
#include "delta_rule_token_gate.cuh"
#include "gated_delta_rule_heads.cuh"
#include "kernel_arguments.cuh"

/// Every sequence of the round has one new token: a block derives that row alone from operands loaded into its lanes' fragments, and
/// stages only its warps' projections and, at a chunk's last row, the chunk's keys and decays.
extern "C" __global__ void __launch_bounds__(mist::gated_delta_rule_heads::threads_per_block) gated_delta_rule_heads_of_one_new_token_per_sequence(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::ValueTokenRowColumnCount value_token_row_column_count,
    const mist::FirstValueColumn first_value_column,
    const mist::DeltaRuleTokenGate* const token_gates,
    const mist::ResidualWeights<const float> residual_weights,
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
    namespace kernel = mist::gated_delta_rule_heads;

    __shared__ kernel::OneNewRowStaging staging;

    cudaGridDependencySynchronize();

    const kernel::BlockValueTile value_tile = kernel::block_value_tile(query_key_head_count, value_dimension);
    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence_of_one_new_token(
        sequence_token_starts, sequence_token_counts, sequence_slots, token_positions, token_count, sequence_slot_count, blockIdx.x);
    const kernel::SequenceValueTile sequence_tile = kernel::sequence_value_tile(
        value_tile,
        sequence,
        queries, keys, values, value_token_row_column_count, first_value_column, token_gates, residual_weights, query_coefficients, decays_to_chunk_end, decays_since_chunk_start, query_key_head_count, key_dimension, value_dimension, value_head_fragments, open_chunk_key_fragments, fragments_per_sequence_slot, first_value_head_fragment, first_open_chunk_rows_fragment, first_open_chunk_keys_fragment);

    if (key_dimension.value == mist::delta_rule_tensor_cores::max_key_dimension && sequence_tile.tile.column_count == kernel::tile_columns) {
        kernel::SequenceValueTile whole_tile_sequence_tile = sequence_tile;

        whole_tile_sequence_tile.inputs.query_key_rows.key_dimension = mist::delta_rule_tensor_cores::max_key_dimension;
        whole_tile_sequence_tile.tile.column_count = kernel::tile_columns;
        kernel::derive_one_new_row(staging, whole_tile_sequence_tile, mist::delta_rule_tensor_cores::max_key_dimension, outputs);
    } else {
        kernel::derive_one_new_row(staging, sequence_tile, key_dimension.value, outputs);
    }
}
