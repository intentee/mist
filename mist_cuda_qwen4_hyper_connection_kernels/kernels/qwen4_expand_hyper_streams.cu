#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"

extern "C" __global__ void qwen4_expand_hyper_streams(
    const __nv_bfloat16* const input_rows,
    const mist::HyperStreamCount stream_count,
    const mist::HyperHiddenSize hidden_size,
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

    const std::uint64_t input_base = static_cast<std::uint64_t>(token) * hidden_size.value;
    const std::uint64_t output_token_base = input_base * stream_count.value;

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        const __nv_bfloat16 value = input_rows[input_base + column];

        for (std::uint32_t stream = 0; stream < stream_count.value; ++stream) {
            const std::uint64_t stream_offset = static_cast<std::uint64_t>(stream) * hidden_size.value;

            output_rows[output_token_base + stream_offset + column] = value;
        }
    }
}
