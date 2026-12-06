#ifndef MIST_CAUSAL_CONVOLUTION_CUH
#define MIST_CAUSAL_CONVOLUTION_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"

namespace mist {

constexpr std::uint32_t convolution_token_chunk_tokens = MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS;

__device__ inline void convolve_sequence_channel(
    const __nv_bfloat16* const inputs,
    const float* const channel_kernels,
    const SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const SequenceSlots<const std::uint32_t> sequence_slots,
    const TokenCount token_count,
    const SequenceSlotCount sequence_slot_count,
    const ChannelCount channel_count,
    const ConvolutionKernelSize kernel_size,
    const RecurrentStateFragments<float* const> recurrent_state_fragments,
    const RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const FirstRecurrentStateFragment convolution_fragment,
    __nv_bfloat16* const outputs,
    const SegmentChunk segment_token_chunk,
    const std::uint32_t channel)
{
    if (channel >= channel_count.value) {
        return;
    }

    const std::uint32_t first_token = sequence_token_starts.elements[segment_token_chunk.sequence];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[segment_token_chunk.sequence];
    const std::uint32_t sequence_slot = sequence_slots.elements[segment_token_chunk.sequence];

    if (sequence_slot >= sequence_slot_count.value || first_token > token_count.value ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    const std::int64_t history_length = static_cast<std::int64_t>(kernel_size.value) - 1;
    float* const state = recurrent_state_fragments.elements
        [(static_cast<std::uint64_t>(sequence_slot) * fragments_per_sequence_slot.value) + convolution_fragment.value];

    const std::uint32_t chunk_first_offset = segment_token_chunk.chunk_of_segment * convolution_token_chunk_tokens;

    if (chunk_first_offset >= sequence_token_count) {
        __trap();
    }

    const std::uint32_t chunk_end_offset = lesser(chunk_first_offset + convolution_token_chunk_tokens, sequence_token_count);

    for (std::uint32_t offset = chunk_first_offset; offset < chunk_end_offset; ++offset) {
        float sum = 0.0F;

        for (std::uint32_t tap = 0; tap < kernel_size.value; ++tap) {
            const std::int64_t relative =
                static_cast<std::int64_t>(offset) + static_cast<std::int64_t>(tap) - history_length;
            const float input =
                relative >= 0
                    ? __bfloat162float(
                          inputs[((static_cast<std::uint64_t>(first_token) +
                                  static_cast<std::uint64_t>(relative)) *
                                     channel_count.value) +
                                 channel])
                    : state[(static_cast<std::uint64_t>(history_length + relative) * channel_count.value) + channel];

            sum = __fmaf_rn(channel_kernels[(static_cast<std::uint64_t>(channel) * kernel_size.value) + tap], input, sum);
        }

        outputs[((static_cast<std::uint64_t>(first_token) + offset) * channel_count.value) + channel] =
            __float2bfloat16_rn(__fmul_rn(sum, sigmoid(sum)));
    }

    if (segment_token_chunk.chunk_of_segment != 0U) {
        return;
    }

    for (std::int64_t row = 0; row < history_length; ++row) {
        const std::int64_t relative =
            static_cast<std::int64_t>(sequence_token_count) - history_length + row;

        state[(static_cast<std::uint64_t>(row) * channel_count.value) + channel] =
            relative >= 0
                ? __bfloat162float(
                      inputs[((static_cast<std::uint64_t>(first_token) +
                              static_cast<std::uint64_t>(relative)) *
                                 channel_count.value) +
                             channel])
                : state[(static_cast<std::uint64_t>(row + sequence_token_count) * channel_count.value) + channel];
    }
}

}

#endif
