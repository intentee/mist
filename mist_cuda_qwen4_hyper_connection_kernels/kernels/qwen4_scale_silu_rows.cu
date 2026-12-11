#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "widening.cuh"

extern "C" __global__ void qwen4_scale_silu_rows(
    const __nv_bfloat16* const input_rows,
    const mist::HyperScaleFactor scale_factor,
    const mist::ColumnCount column_count,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const std::uint64_t row_base = static_cast<std::uint64_t>(token) * column_count.value;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const float scaled = __fmul_rn(mist::widened(input_rows[row_base + column]), scale_factor.value);
        const float activated = __fmul_rn(scaled, mist::sigmoid(scaled));

        output_rows[row_base + column] = __float2bfloat16_rn(activated);
    }
}
