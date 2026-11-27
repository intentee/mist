#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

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
    const __nv_bfloat16* const queries,
    const __nv_bfloat16* const keys,
    const __nv_bfloat16* const values,
    const __nv_bfloat16* const decay_inputs,
    const __nv_bfloat16* const beta_inputs,
    const double* const a_logs,
    const double* const dt_biases,
    const std::uint32_t* const sequence_token_starts,
    const std::uint32_t* const sequence_token_counts,
    const std::uint32_t* const sequence_state_slots,
    const std::uint32_t token_count,
    const std::uint32_t state_slot_count,
    const std::uint32_t query_key_head_count,
    const std::uint32_t key_dimension,
    float* const states,
    __nv_bfloat16* const outputs)
{
    const std::uint32_t value_head_count = gridDim.y;
    const std::uint32_t value_dimension = blockDim.x;
    const std::uint32_t head = blockIdx.y;
    const std::uint32_t query_key_head = head / (value_head_count / query_key_head_count);
    const std::uint32_t first_token = sequence_token_starts[blockIdx.x];
    const std::uint32_t sequence_token_count = sequence_token_counts[blockIdx.x];
    const std::uint32_t state_slot = sequence_state_slots[blockIdx.x];

    if (state_slot >= state_slot_count || first_token > token_count ||
        sequence_token_count > token_count - first_token) {
        __trap();
    }

    float* const state = states + (static_cast<std::uint64_t>(state_slot) * value_head_count + head) *
                                      key_dimension * value_dimension;
    const double decay_rate = exp(a_logs[head]);
    const double dt_bias = dt_biases[head];

    for (std::uint32_t token = first_token; token < first_token + sequence_token_count; ++token) {
        const std::uint64_t head_index = static_cast<std::uint64_t>(token) * value_head_count + head;
        const std::uint64_t query_key_offset =
            (static_cast<std::uint64_t>(token) * query_key_head_count + query_key_head) * key_dimension;
        const double decay =
            exp(__dmul_rn(-decay_rate, softplus(__dadd_rn(widened(decay_inputs[head_index]), dt_bias))));
        const double beta =
            __ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened(beta_inputs[head_index]))));
        double remembered = 0.0;

        for (std::uint32_t row = 0; row < key_dimension; ++row) {
            const double decayed = __dmul_rn(
                static_cast<double>(state[static_cast<std::uint64_t>(row) * value_dimension + threadIdx.x]),
                decay);

            remembered = __fma_rn(decayed, widened(keys[query_key_offset + row]), remembered);
        }

        const double delta =
            __dmul_rn(__dsub_rn(widened(values[head_index * value_dimension + threadIdx.x]), remembered), beta);
        double output = 0.0;

        for (std::uint32_t row = 0; row < key_dimension; ++row) {
            const std::uint64_t cell = static_cast<std::uint64_t>(row) * value_dimension + threadIdx.x;
            const double updated = __fma_rn(
                widened(keys[query_key_offset + row]),
                delta,
                __dmul_rn(static_cast<double>(state[cell]), decay));

            state[cell] = __double2float_rn(updated);
            output = __fma_rn(updated, widened(queries[query_key_offset + row]), output);
        }

        outputs[head_index * value_dimension + threadIdx.x] = __double2bfloat16(output);
    }
}
