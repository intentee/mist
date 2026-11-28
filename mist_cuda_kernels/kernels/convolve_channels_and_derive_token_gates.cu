#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr double pytorch_softplus_threshold = 20.0;

struct ChannelConvolution {
    const __nv_bfloat16* inputs;
    const float* channel_kernels;
    mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts;
    mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts;
    mist::SequenceStateSlots<const std::uint32_t> sequence_state_slots;
    mist::TokenCount token_count;
    mist::StateSlotCount state_slot_count;
    mist::ChannelCount channel_count;
    mist::ConvolutionKernelSize kernel_size;
    float* states;
    __nv_bfloat16* outputs;

    __device__ void convolve(const std::uint32_t sequence, const std::uint32_t channel) const
    {
        const std::uint32_t first_token = sequence_token_starts.elements[sequence];
        const std::uint32_t sequence_token_count = sequence_token_counts.elements[sequence];
        const std::uint32_t state_slot = sequence_state_slots.elements[sequence];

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

                sum = __fmaf_rn(channel_kernels[(static_cast<std::uint64_t>(channel) * kernel_size.value) + tap], input, sum);
            }

            outputs[((static_cast<std::uint64_t>(first_token) + offset) * channel_count.value) + channel] =
                __float2bfloat16_rn(__fmul_rn(sum, mist::sigmoid(sum)));
        }

        for (std::int64_t row = 0; row < history_length; ++row) {
            const std::int64_t relative = static_cast<std::int64_t>(sequence_token_count) - history_length + row;

            state[(static_cast<std::uint64_t>(row) * channel_count.value) + channel] =
                relative >= 0
                    ? __bfloat162float(
                          inputs[((static_cast<std::uint64_t>(first_token) + static_cast<std::uint64_t>(relative)) *
                                  channel_count.value) +
                                 channel])
                    : state[(static_cast<std::uint64_t>(row + sequence_token_count) * channel_count.value) + channel];
        }
    }
};

__device__ double softplus(const double value)
{
    return value > pytorch_softplus_threshold ? value : log1p(exp(value));
}

__device__ double widened(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
}

struct TokenGateDerivation {
    mist::DecayInputs<const __nv_bfloat16> decay_inputs;
    mist::BetaInputs<const __nv_bfloat16> beta_inputs;
    mist::DecayRates<const double> decay_rates;
    mist::DtBiases<const double> dt_biases;
    mist::ValueHeadCount value_head_count;
    mist::DeltaRuleTokenGate* token_gates;

    __device__ void derive(const std::uint64_t token_head) const
    {
        const std::uint64_t head = token_head % value_head_count.value;

        token_gates[token_head] = mist::DeltaRuleTokenGate {
            __double2float_rn(exp(__dmul_rn(
                -decay_rates.elements[head],
                softplus(__dadd_rn(widened(decay_inputs.elements[token_head]), dt_biases.elements[head]))))),
            __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened(beta_inputs.elements[token_head]))))),
        };
    }
};

}

extern "C" __global__ void convolve_channels_and_derive_token_gates(
    const __nv_bfloat16* const inputs,
    const float* const channel_kernels,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceStateSlots<const std::uint32_t> sequence_state_slots,
    const mist::SequenceCount sequence_count,
    const mist::TokenCount token_count,
    const mist::StateSlotCount state_slot_count,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    float* const states,
    __nv_bfloat16* const outputs,
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::DecayRates<const double> decay_rates,
    const mist::DtBiases<const double> dt_biases,
    const mist::ElementCount token_head_count,
    const mist::ValueHeadCount value_head_count,
    mist::DeltaRuleTokenGate* const token_gates)
{
    cudaGridDependencySynchronize();

    if (blockIdx.x < sequence_count.value) {
        const std::uint32_t channel = (blockIdx.y * blockDim.x) + threadIdx.x;

        if (channel < channel_count.value) {
            const ChannelConvolution convolution {
                inputs,
                channel_kernels,
                sequence_token_starts,
                sequence_token_counts,
                sequence_state_slots,
                token_count,
                state_slot_count,
                channel_count,
                kernel_size,
                states,
                outputs,
            };

            convolution.convolve(blockIdx.x, channel);
        }
    } else if (threadIdx.x < mist::threads_per_warp) {
        const std::uint64_t gate_block =
            (static_cast<std::uint64_t>(blockIdx.x - sequence_count.value) * gridDim.y) + blockIdx.y;
        const std::uint64_t token_head = (gate_block * mist::threads_per_warp) + threadIdx.x;

        if (token_head < token_head_count.value) {
            const TokenGateDerivation derivation {
                decay_inputs,
                beta_inputs,
                decay_rates,
                dt_biases,
                value_head_count,
                token_gates,
            };

            derivation.derive(token_head);
        }
    }
}
