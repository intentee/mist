#ifndef MIST_DELTA_RULE_TOKEN_GATE_DERIVATION_CUH
#define MIST_DELTA_RULE_TOKEN_GATE_DERIVATION_CUH

#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>

#include "delta_rule_token_gate.cuh"
#include "kernel_arguments.cuh"

namespace mist {

/// The default threshold of PyTorch's `softplus(input, beta=1, threshold=20)`, which the published Qwen3.5 gated delta net calls with its defaults (transformers `modeling_qwen3_5.py`: `F.softplus(a.float() + self.dt_bias)`).
constexpr double pytorch_softplus_threshold = 20.0;

__device__ inline double softplus(const double value)
{
    return value > pytorch_softplus_threshold ? value : log1p(exp(value));
}

__device__ inline double widened_to_f64(const __nv_bfloat16 value)
{
    return static_cast<double>(__bfloat162float(value));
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

__device__ inline double widened_token_input(
    const TokenRowColumns& columns,
    const std::uint64_t token,
    const std::uint64_t head)
{
    return widened_to_f64(columns.rows[(token * columns.row_column_count) + columns.first_column + head]);
}

__device__ inline DeltaRuleTokenGate derive_token_gate(
    const DeltaRuleTokenGateInputs& inputs,
    const DecayRates<const double> decay_rates,
    const DtBiases<const double> dt_biases,
    const ValueHeadCount value_head_count,
    const std::uint64_t token_value_head)
{
    const std::uint64_t token = token_value_head / value_head_count.value;
    const std::uint64_t head = token_value_head % value_head_count.value;

    return DeltaRuleTokenGate {
        __double2float_rn(__dmul_rn(
            -decay_rates.elements[head],
            softplus(__dadd_rn(widened_token_input(inputs.decay_inputs, token, head), dt_biases.elements[head])))),
        __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened_token_input(inputs.beta_inputs, token, head))))),
    };
}

__device__ inline void derive_token_gate_into(
    const DeltaRuleTokenGateInputs& inputs,
    const DecayRates<const double> decay_rates,
    const DtBiases<const double> dt_biases,
    const ElementCount token_value_head_count,
    const ValueHeadCount value_head_count,
    DeltaRuleTokenGate* const token_gates,
    const std::uint64_t token_value_head)
{
    if (token_value_head >= token_value_head_count.value) {
        return;
    }

    token_gates[token_value_head] = derive_token_gate(inputs, decay_rates, dt_biases, value_head_count, token_value_head);
}

}

#endif
