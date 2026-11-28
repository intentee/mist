#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "delta_rule_token_gate.cuh"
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

extern "C" __global__ void derive_delta_rule_token_gates(
    const mist::DecayInputs<const __nv_bfloat16> decay_inputs,
    const mist::BetaInputs<const __nv_bfloat16> beta_inputs,
    const mist::DecayRates<const double> decay_rates,
    const mist::DtBiases<const double> dt_biases,
    const mist::ElementCount token_head_count,
    const mist::ValueHeadCount value_head_count,
    mist::DeltaRuleTokenGate* const token_gates)
{
    cudaGridDependencySynchronize();

    const std::uint64_t token_head = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (token_head >= token_head_count.value) {
        return;
    }

    const std::uint64_t head = token_head % value_head_count.value;

    token_gates[token_head] = mist::DeltaRuleTokenGate {
        __double2float_rn(exp(__dmul_rn(
            -decay_rates.elements[head],
            softplus(__dadd_rn(widened(decay_inputs.elements[token_head]), dt_biases.elements[head]))))),
        __double2float_rn(__ddiv_rn(1.0, __dadd_rn(1.0, exp(-widened(beta_inputs.elements[token_head]))))),
    };
}
