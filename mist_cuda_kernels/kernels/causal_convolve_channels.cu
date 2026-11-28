#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void causal_convolve_channels(
    const __nv_bfloat16* const inputs,
    const double* const channel_kernels,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceStateSlots<const std::uint32_t> sequence_state_slots,
    const mist::TokenCount token_count,
    const mist::StateSlotCount state_slot_count,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    float* const states,
    __nv_bfloat16* const outputs)
{
    cudaGridDependencySynchronize();

    const std::uint32_t channel = (blockIdx.y * blockDim.x) + threadIdx.x;

    if (channel >= channel_count.value) {
        return;
    }

    const std::uint32_t first_token = sequence_token_starts.elements[blockIdx.x];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[blockIdx.x];
    const std::uint32_t state_slot = sequence_state_slots.elements[blockIdx.x];

    if (state_slot >= state_slot_count.value || first_token > token_count.value ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    const std::int64_t history_length = static_cast<std::int64_t>(kernel_size.value) - 1;
    float* const state =
        states + (static_cast<std::uint64_t>(state_slot) * static_cast<std::uint64_t>(history_length) *
                     channel_count.value);

    for (std::uint32_t offset = 0; offset < sequence_token_count; ++offset) {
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

            sum = __fmaf_rn(
                __double2float_rn(channel_kernels[(static_cast<std::uint64_t>(channel) * kernel_size.value) + tap]),
                input,
                sum);
        }

        outputs[((static_cast<std::uint64_t>(first_token) + offset) * channel_count.value) + channel] =
            __float2bfloat16_rn(__fmul_rn(sum, mist::sigmoid(sum)));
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
