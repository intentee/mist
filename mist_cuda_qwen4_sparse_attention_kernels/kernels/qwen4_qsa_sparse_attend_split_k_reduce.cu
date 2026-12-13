#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t gqa8_head_dim = 256U;
constexpr std::uint32_t gqa8_split_k = 4U;
constexpr std::uint32_t split_k_stride = gqa8_head_dim + 4U;
constexpr std::uint32_t split_k_max_offset = gqa8_head_dim;
constexpr std::uint32_t split_k_sum_offset = gqa8_head_dim + 1U;

}

extern "C" __global__ void __launch_bounds__(gqa8_head_dim) qwen4_qsa_sparse_attend_split_k_reduce(
    const float* const split_k_scratch,
    const mist::QsaGateOutput<const __nv_bfloat16> gate_rows,
    const mist::QueryHeadCount query_head_count,
    const mist::TokenCount token_count,
    const mist::QsaAttentionOutput<__nv_bfloat16> attention_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint64_t total_heads = static_cast<std::uint64_t>(token_count.value) * query_head_count.value;
    const std::uint64_t linear_head = blockIdx.x;
    const std::uint32_t col = threadIdx.x;

    if (linear_head >= total_heads || col >= gqa8_head_dim) {
        return;
    }

    const std::uint64_t head_split_base = linear_head * gqa8_split_k * split_k_stride;
    float split_max[gqa8_split_k];
    float split_sum[gqa8_split_k];
    float global_max = mist::Maximum::identity<float>();
    float nan_value = 0.0F;
    bool any_nan = false;

#pragma unroll
    for (std::uint32_t split = 0U; split < gqa8_split_k; ++split) {
        const std::uint64_t offset = head_split_base + (static_cast<std::uint64_t>(split) * split_k_stride);
        split_max[split] = split_k_scratch[offset + split_k_max_offset];
        split_sum[split] = split_k_scratch[offset + split_k_sum_offset];
        if (isnan(split_max[split])) {
            any_nan = true;
            nan_value = split_max[split];
        } else if (isnan(split_sum[split])) {
            any_nan = true;
            nan_value = split_sum[split];
        } else if (split_sum[split] > 0.0F) {
            global_max = fmaxf(global_max, split_max[split]);
        }
    }

    float total_sum = any_nan ? nan_value : 0.0F;
    float total_weighted = any_nan ? nan_value : 0.0F;

#pragma unroll
    for (std::uint32_t split = 0U; split < gqa8_split_k; ++split) {
        if (split_sum[split] > 0.0F) {
            const std::uint64_t offset = head_split_base + (static_cast<std::uint64_t>(split) * split_k_stride);
            const float scale = expf(__fsub_rn(split_max[split], global_max));
            total_sum = __fmaf_rn(split_sum[split], scale, total_sum);
            total_weighted = __fmaf_rn(split_k_scratch[offset + col], scale, total_weighted);
        }
    }

    const std::uint64_t element_offset = (linear_head * gqa8_head_dim) + col;
    const float attended = mist::widened(__float2bfloat16_rn(__fdiv_rn(total_weighted, total_sum)));
    const float gate_weight = mist::sigmoid(mist::widened(gate_rows.elements[element_offset]));
    attention_output.elements[element_offset] = __float2bfloat16_rn(__fmul_rn(attended, gate_weight));
}
