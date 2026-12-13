#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "causal_convolution.cuh"
#include "delta_rule_token_gate.cuh"
#include "delta_rule_token_gate_derivation.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void convolve_channels_and_derive_token_gates(
    const __nv_bfloat16* const inputs,
    const float* const channel_kernels,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceCount sequence_count,
    const mist::ConvolutionTokenChunks<const mist::SegmentChunk> token_chunks,
    const mist::ConvolutionTokenChunkCount token_chunk_count,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    const mist::RecurrentStateFragments<float* const> recurrent_state_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment convolution_fragment,
    const mist::MidSegmentSnapshotSaves mid_segment_snapshot_saves,
    __nv_bfloat16* const outputs,
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::DecayInputTokenRowColumnCount decay_input_token_row_column_count,
    const mist::FirstDecayInputColumn first_decay_input_column,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::BetaInputTokenRowColumnCount beta_input_token_row_column_count,
    const mist::FirstBetaInputColumn first_beta_input_column,
    const mist::DecayRates<const double> decay_rates,
    const mist::DtBiases<const double> dt_biases,
    const mist::ElementCount token_value_head_count,
    const mist::ValueHeadCount value_head_count,
    mist::DeltaRuleTokenGate* const token_gates,
    const mist::ConvolutionDeferStateUpdate defer_state_update)
{
    cudaGridDependencySynchronize();

    const std::uint32_t convolution_block_count = token_chunk_count.value;

    if (blockIdx.x < convolution_block_count) {
        const mist::SegmentChunk segment_token_chunk = token_chunks.elements[blockIdx.x];

        if (segment_token_chunk.sequence >= sequence_count.value) {
            __trap();
        }

        mist::convolve_sequence_channel(
            inputs,
            channel_kernels,
            mist::convolution_sequence(
                sequence_token_starts, sequence_token_counts, sequence_slots, token_count, sequence_slot_count, segment_token_chunk.sequence),
            channel_count,
            kernel_size,
            recurrent_state_fragments,
            fragments_per_sequence_slot,
            convolution_fragment,
            outputs,
            segment_token_chunk,
            (blockIdx.y * blockDim.x) + threadIdx.x,
            defer_state_update.value != 0U,
            mist::MidSegmentConvolutionSnapshotSaves {mid_segment_snapshot_saves, fragments_per_sequence_slot, convolution_fragment});
    } else {
        const std::uint64_t gate_block =
            (static_cast<std::uint64_t>(blockIdx.x - convolution_block_count) * gridDim.y) + blockIdx.y;

        mist::derive_token_gate_into(
            mist::DeltaRuleTokenGateInputs {
                mist::TokenRowColumns {
                    decay_inputs.elements, decay_input_token_row_column_count.value, first_decay_input_column.value},
                mist::TokenRowColumns {
                    beta_inputs.elements, beta_input_token_row_column_count.value, first_beta_input_column.value},
            },
            decay_rates,
            dt_biases,
            token_value_head_count,
            value_head_count,
            token_gates,
            (gate_block * blockDim.x) + threadIdx.x);
    }
}
