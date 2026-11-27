#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

extern "C" __global__ void causal_convolve_channels(
    const __nv_bfloat16* const inputs,
    const double* const channel_kernels,
    const std::uint32_t* const sequence_token_starts,
    const std::uint32_t* const sequence_token_counts,
    const std::uint32_t* const sequence_state_slots,
    const std::uint32_t token_count,
    const std::uint32_t state_slot_count,
    const std::uint32_t channel_count,
    const std::uint32_t kernel_size,
    float* const states,
    __nv_bfloat16* const outputs)
{
    const std::uint32_t channel = blockIdx.y * blockDim.x + threadIdx.x;

    if (channel >= channel_count) {
        return;
    }

    const std::uint32_t first_token = sequence_token_starts[blockIdx.x];
    const std::uint32_t sequence_token_count = sequence_token_counts[blockIdx.x];
    const std::uint32_t state_slot = sequence_state_slots[blockIdx.x];

    if (state_slot >= state_slot_count || first_token > token_count ||
        sequence_token_count > token_count - first_token) {
        __trap();
    }

    const std::int64_t history_length = static_cast<std::int64_t>(kernel_size) - 1;
    float* const state =
        states + static_cast<std::uint64_t>(state_slot) * static_cast<std::uint64_t>(history_length) *
                     channel_count;

    for (std::uint32_t offset = 0; offset < sequence_token_count; ++offset) {
        double sum = 0.0;

        for (std::uint32_t tap = 0; tap < kernel_size; ++tap) {
            const std::int64_t relative =
                static_cast<std::int64_t>(offset) + static_cast<std::int64_t>(tap) - history_length;
            const double input =
                relative >= 0
                    ? static_cast<double>(__bfloat162float(
                          inputs[(static_cast<std::uint64_t>(first_token) +
                                  static_cast<std::uint64_t>(relative)) *
                                     channel_count +
                                 channel]))
                    : static_cast<double>(
                          state[static_cast<std::uint64_t>(history_length + relative) * channel_count +
                                channel]);

            sum = __fma_rn(
                channel_kernels[static_cast<std::uint64_t>(channel) * kernel_size + tap], input, sum);
        }

        outputs[(static_cast<std::uint64_t>(first_token) + offset) * channel_count + channel] =
            __double2bfloat16(__dmul_rn(sum, __ddiv_rn(1.0, __dadd_rn(1.0, exp(-sum)))));
    }

    for (std::int64_t row = 0; row < history_length; ++row) {
        const std::int64_t relative =
            static_cast<std::int64_t>(sequence_token_count) - history_length + row;

        state[static_cast<std::uint64_t>(row) * channel_count + channel] =
            relative >= 0
                ? __bfloat162float(
                      inputs[(static_cast<std::uint64_t>(first_token) +
                              static_cast<std::uint64_t>(relative)) *
                                 channel_count +
                             channel])
                : state[static_cast<std::uint64_t>(row + sequence_token_count) * channel_count + channel];
    }
}
