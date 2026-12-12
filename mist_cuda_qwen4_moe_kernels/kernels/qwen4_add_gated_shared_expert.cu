#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_moe_arguments.cuh"
#include "widening.cuh"

extern "C" __global__ void qwen4_add_gated_shared_expert(
    const mist::Qwen4RoutedOutputRows<const __nv_bfloat16> routed_output,
    const mist::Qwen4SharedOutputRows<const __nv_bfloat16> shared_output,
    const mist::Qwen4SharedGateWeights<const float> shared_gate_weights,
    const mist::ColumnCount hidden_size,
    const mist::TokenCount token_count,
    const mist::Qwen4CombinedOutputRows<__nv_bfloat16> combined_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t token = blockIdx.x;
    if (token >= token_count.value) {
        return;
    }

    const float gate = shared_gate_weights.elements[token];
    const std::uint64_t row_base = static_cast<std::uint64_t>(token) * hidden_size.value;

    for (std::uint32_t col = threadIdx.x; col < hidden_size.value; col += blockDim.x) {
        const float routed = mist::widened(routed_output.elements[row_base + col]);
        const float shared = mist::widened(shared_output.elements[row_base + col]);
        combined_output.elements[row_base + col] = __float2bfloat16_rn(__fmaf_rn(gate, shared, routed));
    }
}
