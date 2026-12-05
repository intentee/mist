#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "reductions.cuh"

namespace {

/// The default threshold of PyTorch's `softplus(input, beta=1, threshold=20)`, which the published Qwen3.5 gated delta net calls with its defaults (transformers `modeling_qwen3_5.py`: `F.softplus(a.float() + self.dt_bias)`).
constexpr double pytorch_softplus_threshold = 20.0;
constexpr std::uint32_t token_chunk_tokens = MIST_CONVOLUTION_TOKEN_CHUNK_TOKENS;

__device__ double softplus(const double value)
{
    return value > pytorch_softplus_threshold ? value : log1p(exp(value));
}

__device__ double widened(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
}

__device__ void convolve_sequence_channel(
    const __nv_bfloat16* const inputs,
    const float* const channel_kernels,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::TokenCount token_count,
    const mist::SequenceSlotCount sequence_slot_count,
    const mist::ChannelCount channel_count,
    const mist::ConvolutionKernelSize kernel_size,
    const mist::RecurrentStateFragments<float* const> recurrent_state_fragments,
    const mist::RecurrentStateFragmentsPerSequenceSlot fragments_per_sequence_slot,
    const mist::FirstRecurrentStateFragment convolution_fragment,
    __nv_bfloat16* const outputs,
    const mist::SegmentChunk segment_token_chunk,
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

    const std::uint32_t chunk_first_offset = segment_token_chunk.chunk_of_segment * token_chunk_tokens;

    if (chunk_first_offset >= sequence_token_count) {
        __trap();
    }

    const std::uint32_t chunk_end_offset = mist::lesser(chunk_first_offset + token_chunk_tokens, sequence_token_count);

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
            __float2bfloat16_rn(__fmul_rn(sum, mist::sigmoid(sum)));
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

struct TokenRowColumns {
    const __nv_bfloat16* rows;
    std::uint64_t row_column_count;
    std::uint64_t first_column;
};

struct DeltaRuleTokenGateInputs {
    TokenRowColumns decay_inputs;
    TokenRowColumns beta_inputs;
};

__device__ double widened_token_input(
    const TokenRowColumns& columns,
    const std::uint64_t token,
    const std::uint64_t head)
{
    return widened(columns.rows[(token * columns.row_column_count) + columns.first_column + head]);
}

__device__ void derive_token_gate(
    const DeltaRuleTokenGateInputs& inputs,
    const mist::DecayRates<const double> decay_rates,
    const mist::DtBiases<const double> dt_biases,
    const mist::ElementCount token_head_count,
    const mist::ValueHeadCount value_head_count,
    mist::DeltaRuleTokenGate* const token_gates,
    const std::uint64_t token_head)
{
    if (token_head >= token_head_count.value) {
        return;
    }

    const std::uint64_t token = token_head / value_head_count.value;
    const std::uint64_t head = token_head % value_head_count.value;

    token_gates[token_head] = mist::DeltaRuleTokenGate {
        __double2float_rn(__dmul_rn(
            -decay_rates.elements[head],
            softplus(__dadd_rn(widened_token_input(inputs.decay_inputs, token, head), dt_biases.elements[head])))),
        __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened_token_input(inputs.beta_inputs, token, head))))),
    };
}

}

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
    __nv_bfloat16* const outputs,
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::DecayInputTokenRowColumnCount decay_input_token_row_column_count,
    const mist::FirstDecayInputColumn first_decay_input_column,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::BetaInputTokenRowColumnCount beta_input_token_row_column_count,
    const mist::FirstBetaInputColumn first_beta_input_column,
    const mist::DecayRates<const double> decay_rates,
    const mist::DtBiases<const double> dt_biases,
    const mist::ElementCount token_head_count,
    const mist::ValueHeadCount value_head_count,
    mist::DeltaRuleTokenGate* const token_gates)
{
    cudaGridDependencySynchronize();

    const std::uint32_t convolution_block_count = token_chunk_count.value;

    if (blockIdx.x < convolution_block_count) {
        const mist::SegmentChunk segment_token_chunk = token_chunks.elements[blockIdx.x];

        if (segment_token_chunk.sequence >= sequence_count.value) {
            __trap();
        }

        convolve_sequence_channel(
            inputs,
            channel_kernels,
            sequence_token_starts,
            sequence_token_counts,
            sequence_slots,
            token_count,
            sequence_slot_count,
            channel_count,
            kernel_size,
            recurrent_state_fragments,
            fragments_per_sequence_slot,
            convolution_fragment,
            outputs,
            segment_token_chunk,
            (blockIdx.y * blockDim.x) + threadIdx.x);
    } else if (threadIdx.x < mist::threads_per_warp) {
        const std::uint64_t gate_block =
            (static_cast<std::uint64_t>(blockIdx.x - convolution_block_count) * gridDim.y) + blockIdx.y;

        derive_token_gate(
            DeltaRuleTokenGateInputs {
                TokenRowColumns {
                    decay_inputs.elements, decay_input_token_row_column_count.value, first_decay_input_column.value},
                TokenRowColumns {
                    beta_inputs.elements, beta_input_token_row_column_count.value, first_beta_input_column.value},
            },
            decay_rates,
            dt_biases,
            token_head_count,
            value_head_count,
            token_gates,
            (gate_block * mist::threads_per_warp) + threadIdx.x);
    }
}
