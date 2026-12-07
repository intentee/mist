#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "causal_convolution.cuh"
#include "delta_rule_chunk_coefficient_derivation.cuh"
#include "delta_rule_chunks.cuh"
#include "delta_rule_token_gate.cuh"
#include "delta_rule_token_gate_derivation.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

/// One thread per query and key channel of the widest head, which then derive its chunk coefficients as warps.
constexpr unsigned int channel_thread_count = 2 * mist::delta_rule_chunk_coefficient_derivation::max_key_dimension;
constexpr std::uint32_t coefficient_warps = channel_thread_count / mist::threads_per_warp;
constexpr unsigned int threads_per_block = channel_thread_count + mist::threads_per_warp;
/// The pinned nvcc 13.2 compiles `__syncthreads` to `bar.sync 0`, so the channel threads synchronize among themselves on barrier 1.
constexpr unsigned int channel_threads_barrier_id = 1;

}

extern "C" __global__ void __launch_bounds__(threads_per_block)
    derive_delta_rule_inputs_of_one_new_token_per_sequence(
        const __nv_bfloat16* const inputs,
        const float* const channel_kernels,
        const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
        const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
        const mist::SequenceSlots<const std::uint32_t> sequence_slots,
        const mist::RecurrentStateFragments<float* const> convolution_fragments,
        __nv_bfloat16* const convolved,
        const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
        const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
        const mist::DecayRates<const double> decay_rates,
        const mist::DtBiases<const double> dt_biases,
        mist::DeltaRuleTokenGate* const token_gates,
        const __nv_bfloat16* const coefficient_input_rows,
        const mist::TokenPositions<const std::uint32_t> token_positions,
        const mist::RecurrentStateFragments<float* const> open_chunk_row_fragments,
        const mist::RecurrentStateFragments<__nv_bfloat16* const> open_chunk_key_fragments,
        __nv_bfloat16* const normalized_queries,
        __nv_bfloat16* const normalized_keys,
        float* const residual_weights,
        float* const query_coefficients,
        float* const decays_to_chunk_end,
        float* const decays_since_chunk_start,
        const mist::SequenceCount sequence_count,
        const mist::TokenCount token_count,
        const mist::SequenceSlotCount convolution_sequence_slot_count,
        const mist::ChannelCount channel_count,
        const mist::ConvolutionKernelSize kernel_size,
        const mist::RecurrentStateFragmentsPerSequenceSlot convolution_fragments_per_sequence_slot,
        const mist::FirstRecurrentStateFragment convolution_fragment,
        const mist::DecayInputTokenRowColumnCount decay_input_token_row_column_count,
        const mist::FirstDecayInputColumn first_decay_input_column,
        const mist::BetaInputTokenRowColumnCount beta_input_token_row_column_count,
        const mist::FirstBetaInputColumn first_beta_input_column,
        const mist::InputTokenRowColumnCount coefficient_input_token_row_column_count,
        const mist::FirstInputColumn first_query_column,
        const mist::FirstKeyColumn first_key_column,
        const mist::SequenceSlotCount delta_rule_sequence_slot_count,
        const mist::QueryKeyHeadCount query_key_head_count,
        const mist::ValueHeadCount value_head_count,
        const mist::KeyDimension key_dimension,
        const mist::ValueDimension value_dimension,
        const mist::RecurrentStateFragmentsPerSequenceSlot delta_rule_fragments_per_sequence_slot,
        const mist::FirstOpenChunkRowsFragment first_open_chunk_rows_fragment,
        const mist::FirstOpenChunkKeysFragment first_open_chunk_keys_fragment,
        const mist::Epsilon epsilon,
        const mist::NormalizedRowScale query_scale
)
{
    cudaGridDependencySynchronize();

    __shared__ mist::delta_rule_chunk_coefficient_derivation::ChunkCoefficientStaging staging;

    const mist::DeltaRuleSequence sequence = mist::delta_rule_sequence(
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_positions,
        token_count,
        delta_rule_sequence_slot_count,
        blockIdx.x);

    if (sequence.token_count != 1) {
        __trap();
    }

    const mist::SegmentChunk segment_chunk {blockIdx.x, 0};
    const auto convolve_channel = [&](const std::uint32_t channel) {
        mist::convolve_sequence_channel(
            inputs,
            channel_kernels,
            sequence_token_starts,
            sequence_token_counts,
            sequence_slots,
            token_count,
            convolution_sequence_slot_count,
            channel_count,
            kernel_size,
            convolution_fragments,
            convolution_fragments_per_sequence_slot,
            convolution_fragment,
            convolved,
            segment_chunk,
            channel);
    };
    const std::uint32_t query_key_channel_count = query_key_head_count.value * key_dimension.value;

    if (blockIdx.y >= query_key_head_count.value) {
        if (threadIdx.x < channel_thread_count) {
            convolve_channel(
                first_key_column.value + query_key_channel_count + ((blockIdx.y - query_key_head_count.value) * channel_thread_count) +
                threadIdx.x);
        }

        return;
    }

    const std::uint32_t query_key_head = blockIdx.y;
    const std::uint32_t head_first_channel = query_key_head * key_dimension.value;

    if (threadIdx.x < channel_thread_count) {
        if (threadIdx.x < key_dimension.value) {
            convolve_channel(first_query_column.value + head_first_channel + threadIdx.x);
        } else if (threadIdx.x < 2 * key_dimension.value) {
            convolve_channel(first_key_column.value + head_first_channel + threadIdx.x - key_dimension.value);
        }

        __barrier_sync_count(channel_threads_barrier_id, channel_thread_count);
    } else {
        const std::uint32_t value_heads_per_query_key_head = value_head_count.value / query_key_head_count.value;
        const std::uint32_t value_head_in_group = threadIdx.x - channel_thread_count;

        if (value_head_in_group < value_heads_per_query_key_head) {
            const std::uint64_t token_value_head = (static_cast<std::uint64_t>(sequence.first_token) * value_head_count.value) +
                                             (static_cast<std::uint64_t>(query_key_head) * value_heads_per_query_key_head) +
                                             value_head_in_group;
            const mist::DeltaRuleTokenGate gate = mist::derive_token_gate(
                mist::DeltaRuleTokenGateInputs {
                    mist::TokenRowColumns {decay_inputs.elements, decay_input_token_row_column_count.value, first_decay_input_column.value},
                    mist::TokenRowColumns {beta_inputs.elements, beta_input_token_row_column_count.value, first_beta_input_column.value},
                },
                decay_rates,
                dt_biases,
                value_head_count,
                token_value_head);

            token_gates[token_value_head] = gate;
            staging.log_decays_since_chunk_start[value_head_in_group][sequence.first_token_chunk_row] = gate.log_decay;
            staging.token_betas[value_head_in_group][sequence.first_token_chunk_row] = gate.beta;
        }
    }

    mist::delta_rule_chunk_coefficient_derivation::normalize_and_derive_chunk_coefficients_of_query_key_head<true, coefficient_warps>(
        staging,
        coefficient_input_rows,
        coefficient_input_token_row_column_count,
        first_query_column,
        first_key_column,
        epsilon,
        query_scale,
        token_gates,
        token_positions,
        sequence_token_starts,
        sequence_token_counts,
        sequence_slots,
        token_count,
        sequence_count,
        delta_rule_sequence_slot_count,
        value_head_count,
        key_dimension,
        value_dimension,
        open_chunk_row_fragments,
        open_chunk_key_fragments,
        delta_rule_fragments_per_sequence_slot,
        first_open_chunk_rows_fragment,
        first_open_chunk_keys_fragment,
        normalized_queries,
        normalized_keys,
        residual_weights,
        query_coefficients,
        decays_to_chunk_end,
        decays_since_chunk_start,
        segment_chunk,
        query_key_head,
        query_key_head_count);
}
