#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_ple_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr float gate_clamp_epsilon = 1.0e-6F;
constexpr float zero_value = 0.0F;
constexpr float positive_sign = 1.0F;
constexpr float negative_sign = -1.0F;

}

extern "C" __global__ void qwen4_ple_signed_sqrt_gate(
    const mist::PleKeyNormed<const __nv_bfloat16> key_normed,
    const mist::PleQueryNormed<const __nv_bfloat16> query_normed,
    const mist::PleValueRows<const __nv_bfloat16> value_rows,
    const mist::PleStreamCount stream_count,
    const mist::PleHiddenSize hidden_size,
    const mist::TokenCount token_count,
    __nv_bfloat16* const gated_value_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint64_t total_pairs = static_cast<std::uint64_t>(token_count.value) * stream_count.value;
    const std::uint64_t linear_pair = blockIdx.x;

    if (linear_pair >= total_pairs) {
        return;
    }

    const std::uint64_t token = linear_pair / stream_count.value;
    const std::uint64_t stream_offset = linear_pair * hidden_size.value;
    const std::uint64_t value_offset = token * hidden_size.value;
    float dot_product = zero_value;

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        const float key_value = mist::widened(key_normed.elements[stream_offset + column]);
        const float query_value = mist::widened(query_normed.elements[stream_offset + column]);

        dot_product = __fmaf_rn(key_value, query_value, dot_product);
    }

    const float reduced_dot = mist::block_sum(dot_product, warp_sums);
    const float scaled_gate = __fdiv_rn(reduced_dot, __fsqrt_rn(static_cast<float>(hidden_size.value)));
    float gate_sign = zero_value;
    if (scaled_gate > zero_value) {
        gate_sign = positive_sign;
    } else if (scaled_gate < zero_value) {
        gate_sign = negative_sign;
    }
    const float signed_sqrt = __fmul_rn(__fsqrt_rn(fmaxf(fabsf(scaled_gate), gate_clamp_epsilon)), gate_sign);
    const float gate = mist::sigmoid(signed_sqrt);

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        const float value = mist::widened(value_rows.elements[value_offset + column]);

        gated_value_output[stream_offset + column] = __float2bfloat16_rn(__fmul_rn(gate, value));
    }
}
