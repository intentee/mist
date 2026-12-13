#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "causal_convolution.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void commit_convolution_history(
    const __nv_bfloat16* const saved_inputs,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> accepted_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceCount sequence_count,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    const mist::RecurrentStateFragments<float* const> recurrent_state_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::LayerConvolutionFragments<const std::uint32_t> layer_conv_fragments,
    const mist::ConvolutionLayerCount layer_count,
    const mist::ConvolutionLayerInputStrideElements layer_input_stride_elements)
{
    cudaGridDependencySynchronize();

    const std::uint32_t channel = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::uint32_t combined = blockIdx.y;
    const std::uint32_t sequence = combined % sequence_count.value;
    const std::uint32_t layer = combined / sequence_count.value;

    if (channel >= channel_count.value || layer >= layer_count.value) {
        return;
    }

    const std::uint32_t accepted = accepted_token_counts.elements[sequence];
    if (accepted == 0U) {
        return;
    }

    const std::uint32_t first_token = sequence_token_starts.elements[sequence];
    const std::uint32_t slot = sequence_slots.elements[sequence];
    if (slot >= sequence_slot_count.value || first_token > token_count.value ||
        accepted > token_count.value - first_token) {
        __trap();
    }

    const std::uint32_t conv_fragment = layer_conv_fragments.elements[layer];
    float* const state = recurrent_state_fragments.elements
        [(static_cast<std::uint64_t>(slot) * fragments_per_sequence_slot.value) + conv_fragment];
    const __nv_bfloat16* const layer_inputs =
        saved_inputs + (static_cast<std::uint64_t>(layer) * layer_input_stride_elements.value);
    const std::int64_t history_length = static_cast<std::int64_t>(kernel_size.value) - 1;
    const mist::ConvolutionHistorySource history_source {
        layer_inputs,
        first_token,
        channel_count.value,
        history_length,
        state,
        channel,
    };

    mist::store_convolution_history_before(history_source, state, accepted);
}
