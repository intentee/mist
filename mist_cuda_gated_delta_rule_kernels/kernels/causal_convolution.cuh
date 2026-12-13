#ifndef MIST_CAUSAL_CONVOLUTION_CUH
#define MIST_CAUSAL_CONVOLUTION_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "activations.cuh"
#include "mid_segment_snapshot_saves.cuh"
#include "kernel_arguments.cuh"
#include "lesser.cuh"

namespace mist {

constexpr std::uint32_t convolution_token_chunk_tokens = MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS;
constexpr std::uint32_t convolution_max_kernel_size = MIST_CONVOLUTION_MAX_KERNEL_SIZE;

static_assert(convolution_max_kernel_size - 1 <= convolution_token_chunk_tokens);

struct ConvolutionDeferStateUpdate {
    std::uint32_t value;
};

struct ConvolutionLayerCount {
    std::uint32_t value;
};

struct ConvolutionLayerInputStrideElements {
    std::uint64_t value;
};

template <typename Element>
struct LayerConvolutionFragments {
    Element* elements;
};

struct ConvolutionHistorySource {
    const __nv_bfloat16* round_inputs;
    std::uint64_t segment_first_round_token;
    std::uint32_t channel_count;
    std::int64_t history_row_count;
    const float* history_before_segment;
    std::uint32_t channel;
};

__device__ inline void store_convolution_history_before(
    const ConvolutionHistorySource& source, float* const destination, const std::uint32_t token_count_in_segment)
{
    for (std::int64_t row = 0; row < source.history_row_count; ++row) {
        const std::int64_t relative = static_cast<std::int64_t>(token_count_in_segment) - source.history_row_count + row;

        destination[(static_cast<std::uint64_t>(row) * source.channel_count) + source.channel] =
            relative >= 0
                ? __bfloat162float(
                      source.round_inputs
                          [((source.segment_first_round_token + static_cast<std::uint64_t>(relative)) * source.channel_count) + source.channel])
                : source.history_before_segment
                      [(static_cast<std::uint64_t>(row + token_count_in_segment) * source.channel_count) + source.channel];
    }
}

struct ConvolutionSegment {
    std::uint32_t sequence;
    std::uint32_t token_count;
};

struct MidSegmentConvolutionSnapshotSaves {
    MidSegmentSnapshotSaves saves;
    RecurrentStateFragmentsPerSequenceSlot fragments_per_snapshot;
    FirstRecurrentStateFragment convolution_fragment;
};

__device__ inline void store_mid_segment_convolution_snapshots(
    const ConvolutionHistorySource& history_source, const ConvolutionSegment segment, const MidSegmentConvolutionSnapshotSaves& mid_segment_snapshot_saves)
{
    const MidSegmentSnapshotSaves& saves = mid_segment_snapshot_saves.saves;
    const MidSegmentSnapshotIndexRange snapshot_range = mid_segment_snapshot_range_of(saves, segment.sequence);

    for (std::uint32_t snapshot = snapshot_range.first; snapshot < snapshot_range.end; ++snapshot) {
        const std::uint32_t snapshot_token_count_in_segment = saves.snapshot_token_counts_in_segment[snapshot];

        if (snapshot_token_count_in_segment == 0U || snapshot_token_count_in_segment >= segment.token_count) {
            __trap();
        }

        store_convolution_history_before(
            history_source,
            mid_segment_snapshot_fragment_destination(
                saves, snapshot, mid_segment_snapshot_saves.fragments_per_snapshot.value, mid_segment_snapshot_saves.convolution_fragment.value),
            snapshot_token_count_in_segment);
    }
}

/// A sequence's tokens in the round and the slot of its convolution state.
struct ConvolutionSequence {
    std::uint32_t first_token;
    std::uint32_t token_count;
    std::uint32_t sequence_slot;
};

__device__ inline ConvolutionSequence convolution_sequence(
    const SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const SequenceSlots<const std::uint32_t> sequence_slots,
    const TokenCount token_count,
    const SequenceSlotCount sequence_slot_count,
    const std::uint32_t sequence)
{
    const std::uint32_t first_token = sequence_token_starts.elements[sequence];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[sequence];
    const std::uint32_t sequence_slot = sequence_slots.elements[sequence];

    if (sequence_slot >= sequence_slot_count.value || first_token > token_count.value ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    return ConvolutionSequence {first_token, sequence_token_count, sequence_slot};
}

template <typename... OptionalMidSegmentConvolutionSnapshotSaves>
__device__ inline void convolve_sequence_channel(
    const __nv_bfloat16* const inputs,
    const float* const channel_kernels,
    const ConvolutionSequence sequence,
    const ChannelCount channel_count,
    const ConvolutionKernelSize kernel_size,
    const RecurrentStateFragments<float* const> recurrent_state_fragments,
    const RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const FirstRecurrentStateFragment convolution_fragment,
    __nv_bfloat16* const outputs,
    const SegmentChunk segment_token_chunk,
    const std::uint32_t channel,
    const bool defer_state_update,
    const OptionalMidSegmentConvolutionSnapshotSaves&... optional_mid_segment_convolution_snapshot_saves)
{
    if (channel >= channel_count.value) {
        return;
    }

    const std::uint32_t first_token = sequence.first_token;
    const std::uint32_t sequence_token_count = sequence.token_count;
    const std::int64_t history_length = static_cast<std::int64_t>(kernel_size.value) - 1;
    float* const state = recurrent_state_fragments.elements
        [(static_cast<std::uint64_t>(sequence.sequence_slot) * fragments_per_sequence_slot.value) + convolution_fragment.value];

    const std::uint32_t chunk_first_offset = segment_token_chunk.chunk_of_segment * convolution_token_chunk_tokens;

    if (chunk_first_offset >= sequence_token_count) {
        __trap();
    }

    const std::uint32_t chunk_end_offset = lesser(chunk_first_offset + convolution_token_chunk_tokens, sequence_token_count);
    const std::uint32_t first_tap_slot = convolution_max_kernel_size - kernel_size.value;
    const auto input_at = [&](const std::uint64_t sequence_offset) {
        return __bfloat162float(inputs[((static_cast<std::uint64_t>(first_token) + sequence_offset) * channel_count.value) + channel]);
    };
    float tap_slots[convolution_max_kernel_size];
    float input_window[convolution_max_kernel_size];

#pragma unroll
    for (std::uint32_t slot = 0; slot < convolution_max_kernel_size; ++slot) {
        tap_slots[slot] =
            slot >= first_tap_slot ? channel_kernels[(static_cast<std::uint64_t>(channel) * kernel_size.value) + (slot - first_tap_slot)] : 0.0F;
    }

#pragma unroll
    for (std::uint32_t slot = 0; slot + 1 < convolution_max_kernel_size; ++slot) {
        const std::int64_t relative =
            static_cast<std::int64_t>(chunk_first_offset) + static_cast<std::int64_t>(slot) - (static_cast<std::int64_t>(convolution_max_kernel_size) - 1);

        if (slot < first_tap_slot) {
            input_window[slot] = 0.0F;
        } else if (relative >= 0) {
            input_window[slot] = input_at(static_cast<std::uint64_t>(relative));
        } else {
            input_window[slot] = state[(static_cast<std::uint64_t>(history_length + relative) * channel_count.value) + channel];
        }
    }

    for (std::uint32_t offset = chunk_first_offset; offset < chunk_end_offset; ++offset) {
        float sum = 0.0F;

        input_window[convolution_max_kernel_size - 1] = input_at(offset);

#pragma unroll
        for (std::uint32_t slot = 0; slot < convolution_max_kernel_size; ++slot) {
            if (slot >= first_tap_slot) {
                sum = __fmaf_rn(tap_slots[slot], input_window[slot], sum);
            }
        }

        outputs[((static_cast<std::uint64_t>(first_token) + offset) * channel_count.value) + channel] =
            __float2bfloat16_rn(__fmul_rn(sum, sigmoid(sum)));

#pragma unroll
        for (std::uint32_t slot = 0; slot + 1 < convolution_max_kernel_size; ++slot) {
            input_window[slot] = input_window[slot + 1];
        }
    }

    if (segment_token_chunk.chunk_of_segment != 0U) {
        return;
    }

    const ConvolutionHistorySource history_source {inputs, first_token, channel_count.value, history_length, state, channel};

    (store_mid_segment_convolution_snapshots(
         history_source, ConvolutionSegment {segment_token_chunk.sequence, sequence_token_count}, optional_mid_segment_convolution_snapshot_saves),
     ...);
    if (!defer_state_update) {
        store_convolution_history_before(history_source, state, sequence_token_count);
    }
}

}

#endif
