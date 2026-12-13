#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_ple_arguments.cuh"

namespace {

constexpr std::uint32_t max_ple_conv_kernel_size = 8;
constexpr std::uint32_t max_ple_conv_state_length = 16;

}

extern "C" __global__ void qwen4_ple_commit_conv_history(
    const __nv_bfloat16* const conv_input,
    const mist::PleConvStates<__nv_bfloat16> conv_states,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> accepted_token_counts,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    const mist::PleConvDilation dilation,
    const mist::SequenceCount sequence_count,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t channel = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::uint32_t sequence = blockIdx.y;

    if (channel >= channel_count.value || sequence >= sequence_count.value) {
        return;
    }

    const std::uint32_t accepted = accepted_token_counts.elements[sequence];
    if (accepted == 0U || kernel_size.value == 0U || dilation.value == 0U ||
        kernel_size.value > max_ple_conv_kernel_size) {
        return;
    }

    const std::uint32_t state_length = (kernel_size.value - 1U) * dilation.value;
    if (state_length == 0U || state_length > max_ple_conv_state_length) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[sequence];
    const std::uint32_t token_start = sequence_token_starts.elements[sequence];
    const std::uint64_t slot_state_base =
        static_cast<std::uint64_t>(slot) * state_length * channel_count.value;

    __nv_bfloat16 old_history[max_ple_conv_state_length] {};
    for (std::uint32_t age = 0U; age < state_length; ++age) {
        old_history[age] =
            conv_states.elements[slot_state_base + (static_cast<std::uint64_t>(age) * channel_count.value) + channel];
    }

    for (std::uint32_t age = 0U; age < state_length; ++age) {
        const std::int64_t relative =
            static_cast<std::int64_t>(accepted) - static_cast<std::int64_t>(state_length) + static_cast<std::int64_t>(age);
        const __nv_bfloat16 value = relative >= 0
            ? conv_input[(static_cast<std::uint64_t>(token_start + static_cast<std::uint32_t>(relative)) * channel_count.value) + channel]
            : old_history[age + accepted];
        conv_states.elements[slot_state_base + (static_cast<std::uint64_t>(age) * channel_count.value) + channel] = value;
    }
}
