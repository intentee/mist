#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "delta_rule_chunk_coefficient_derivation.cuh"
#include "delta_rule_chunks.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void __launch_bounds__(mist::delta_rule_chunk_coefficient_derivation::threads_per_block)
    normalize_delta_rule_heads_and_derive_chunk_coefficients_deferred(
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
        float* const decays_since_chunk_start)
{
    cudaGridDependencySynchronize();

    __shared__ mist::delta_rule_chunk_coefficient_derivation::ChunkCoefficientStaging staging;

    if (blockIdx.x >= sequence_count.value) {
        __trap();
    }

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence_deferred(
        sequence_token_starts, sequence_token_counts, sequence_slots, token_positions, token_count, sequence_slot_count, blockIdx.x);
    const std::uint32_t chunk_count = mist::delta_rule_chunk_count(sequence);
    const bool cache_first_chunk_open_rows = sequence.first_token_chunk_row < mist::tokens_per_delta_rule_chunk - 1U;

    for (std::uint32_t chunk_ordinal = 0; chunk_ordinal < chunk_count; ++chunk_ordinal) {
        if (chunk_ordinal > 0) {
            __syncthreads();
        }

        mist::delta_rule_chunk_coefficient_derivation::normalize_and_derive_chunk_coefficients_of_query_key_head<false, mist::tokens_per_delta_rule_chunk, false>(
            staging,
            input_rows,
            input_token_row_column_count,
            first_query_column,
            first_key_column,
            epsilon,
            query_scale,
            token_gates,
            sequence,
            mist::delta_rule_chunk(sequence, chunk_ordinal),
            value_head_count,
            key_dimension,
            value_dimension,
            open_chunk_row_fragments,
            open_chunk_key_fragments,
            fragments_per_sequence_slot,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
            normalized_queries,
            normalized_keys,
            residual_weights,
            query_coefficients,
            decays_to_chunk_end,
            decays_since_chunk_start,
            blockIdx.y,
            mist::QueryKeyHeadCount {gridDim.y},
            chunk_ordinal == 0 && cache_first_chunk_open_rows);
    }
}
