#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_ple_arguments.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t max_ple_conv_kernel_size = 8;
constexpr std::uint32_t max_ple_conv_state_length = 16;

}

extern "C" __global__ void qwen4_ple_dilated_conv1d_silu_add(
    const __nv_bfloat16* const conv_input,
    const mist::PleGatedValueRows<const __nv_bfloat16> gated_value,
    const mist::PleConvWeights<const __nv_bfloat16> conv_weight,
    const mist::PleConvStates<__nv_bfloat16> conv_states,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    const mist::PleConvDilation dilation,
    const mist::SequenceCount sequence_count,
    const mist::PleHiddenStatesIo<__nv_bfloat16> hidden_states_io,
    const mist::PleDeferStateUpdate defer_state_update,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t channel = (blockIdx.x * blockDim.x) + threadIdx.x;
    const std::uint32_t sequence = blockIdx.y;

    if (channel >= channel_count.value || sequence >= sequence_count.value) {
        return;
    }

    const std::uint32_t token_count = sequence_token_counts.elements[sequence];

    if (token_count == 0U) {
        return;
    }

    if (kernel_size.value == 0U || dilation.value == 0U || kernel_size.value > max_ple_conv_kernel_size) {
        return;
    }

    const std::uint32_t state_length = (kernel_size.value - 1U) * dilation.value;

    if (state_length > max_ple_conv_state_length) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[sequence];
    const std::uint32_t token_start = sequence_token_starts.elements[sequence];
    const std::uint64_t weight_base = static_cast<std::uint64_t>(channel) * kernel_size.value;
    const std::uint64_t slot_state_base =
        static_cast<std::uint64_t>(slot) * state_length * channel_count.value;

    float weights[max_ple_conv_kernel_size] {};
    for (std::uint32_t tap = 0; tap < kernel_size.value; ++tap) {
        weights[tap] = mist::widened(conv_weight.elements[weight_base + tap]);
    }

    __nv_bfloat16 history[max_ple_conv_state_length] {};
    for (std::uint32_t age = 0; age < state_length; ++age) {
        history[age] =
            conv_states.elements[slot_state_base + (static_cast<std::uint64_t>(age) * channel_count.value) + channel];
    }

    std::uint32_t head = 0U;

    for (std::uint32_t step = 0; step < token_count; ++step) {
        const std::uint64_t token_offset =
            (static_cast<std::uint64_t>(token_start + step) * channel_count.value) + channel;
        const __nv_bfloat16 current_bf16 = conv_input[token_offset];
        const float current_value = mist::widened(current_bf16);
        float convolution_sum = 0.0F;

        for (std::uint32_t tap = 0; tap + 1U < kernel_size.value; ++tap) {
            const std::uint32_t age_index = (head + (tap * dilation.value)) % state_length;

            convolution_sum = __fmaf_rn(mist::widened(history[age_index]), weights[tap], convolution_sum);
        }

        convolution_sum = __fmaf_rn(current_value, weights[kernel_size.value - 1U], convolution_sum);

        const float conv_activated = __fmul_rn(convolution_sum, mist::sigmoid(convolution_sum));
        const float ple_output = __fadd_rn(mist::widened(gated_value.elements[token_offset]), conv_activated);
        const float updated_hidden =
            __fadd_rn(mist::widened(hidden_states_io.elements[token_offset]), ple_output);

        hidden_states_io.elements[token_offset] = __float2bfloat16_rn(updated_hidden);

        if (state_length > 0U) {
            history[head] = current_bf16;
            head = (head + 1U) % state_length;
        }
    }

    if (defer_state_update.value == 0U) {
        for (std::uint32_t age = 0; age < state_length; ++age) {
            const std::uint32_t ring_index = (head + age) % state_length;

            conv_states.elements[slot_state_base + (static_cast<std::uint64_t>(age) * channel_count.value) + channel] =
                history[ring_index];
        }
    }
}
