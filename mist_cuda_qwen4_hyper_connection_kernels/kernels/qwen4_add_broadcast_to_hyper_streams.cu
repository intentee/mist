#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"

namespace {

struct BroadcastRows {
    const __nv_bfloat16* elements;
};

}

extern "C" __global__ void qwen4_add_broadcast_to_hyper_streams(
    const __nv_bfloat16* const stream_rows,
    const BroadcastRows broadcast_rows,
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

    const std::uint64_t broadcast_base = static_cast<std::uint64_t>(token) * hidden_size.value;
    const std::uint64_t stream_token_base = broadcast_base * stream_count.value;

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        const float broadcast_value = __bfloat162float(broadcast_rows.elements[broadcast_base + column]);

        for (std::uint32_t stream = 0; stream < stream_count.value; ++stream) {
            const std::uint64_t stream_offset =
                stream_token_base + (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
            const float sum = __fadd_rn(__bfloat162float(stream_rows[stream_offset]), broadcast_value);

            output_rows[stream_offset] = __float2bfloat16_rn(sum);
        }
    }
}
