#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"

namespace {

constexpr double pytorch_softplus_threshold = 20.0;

__device__ double softplus(const double value)
{
    return value > pytorch_softplus_threshold ? value : log1p(exp(value));
}

__device__ double widened(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
}

}

extern "C" __global__ void gated_delta_rule_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::Values<const __nv_bfloat16> values,
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::ALogs<const double> a_logs,
    const mist::DtBiases<const double> dt_biases,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::SequenceStateSlots<const std::uint32_t> sequence_state_slots,
    const mist::TokenCount token_count,
    const mist::StateSlotCount state_slot_count,
    const mist::QueryKeyHeadCount query_key_head_count,
    const mist::KeyDimension key_dimension,
    float* const states,
    __nv_bfloat16* const outputs)
{
    const std::uint32_t value_head_count = gridDim.y;
    const std::uint32_t value_dimension = blockDim.x;
    const std::uint32_t head = blockIdx.y;
    const std::uint32_t query_key_head = head / (value_head_count / query_key_head_count.value);
    const std::uint32_t first_token = sequence_token_starts.elements[blockIdx.x];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[blockIdx.x];
    const std::uint32_t state_slot = sequence_state_slots.elements[blockIdx.x];

    if (state_slot >= state_slot_count.value || first_token > token_count.value ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    float* const state = states + (((static_cast<std::uint64_t>(state_slot) * value_head_count) + head) *
                                      key_dimension.value * value_dimension);
    const double decay_rate = exp(a_logs.elements[head]);
    const double dt_bias = dt_biases.elements[head];

    for (std::uint32_t token = first_token; token < first_token + sequence_token_count; ++token) {
        const std::uint64_t head_index = (static_cast<std::uint64_t>(token) * value_head_count) + head;
        const std::uint64_t query_key_offset =
            ((static_cast<std::uint64_t>(token) * query_key_head_count.value) + query_key_head) * key_dimension.value;
        const double decay =
            exp(__dmul_rn(-decay_rate, softplus(__dadd_rn(widened(decay_inputs.elements[head_index]), dt_bias))));
        const double beta =
            __ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened(beta_inputs.elements[head_index]))));
        double remembered = 0.0;

        for (std::uint32_t row = 0; row < key_dimension.value; ++row) {
            const double decayed = __dmul_rn(
                static_cast<double>(state[(static_cast<std::uint64_t>(row) * value_dimension) + threadIdx.x]),
                decay);

            remembered = __fma_rn(decayed, widened(keys.elements[query_key_offset + row]), remembered);
        }

        const double delta =
            __dmul_rn(__dsub_rn(widened(values.elements[(head_index * value_dimension) + threadIdx.x]), remembered), beta);
        double output = 0.0;

        for (std::uint32_t row = 0; row < key_dimension.value; ++row) {
            const std::uint64_t cell = (static_cast<std::uint64_t>(row) * value_dimension) + threadIdx.x;
            const double updated = __fma_rn(
                widened(keys.elements[query_key_offset + row]),
                delta,
                __dmul_rn(static_cast<double>(state[cell]), decay));

            state[cell] = __double2float_rn(updated);
            output = __fma_rn(updated, widened(queries.elements[query_key_offset + row]), output);
        }

        outputs[(head_index * value_dimension) + threadIdx.x] = __double2bfloat16(output);
    }
}
