#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "widening.cuh"

extern "C" __global__ void qwen4_hyper_stream_mix(
    const mist::HyperMixLogits<const __nv_bfloat16> mix_logits,
    const mist::HyperNormedStreams<const __nv_bfloat16> normed_streams,
    const mist::HyperStreamCount stream_count,
    const mist::HyperHiddenSize hidden_size,
    const mist::TokenCount token_count,
    __nv_bfloat16* const mixed_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const std::uint64_t token_hidden_base = static_cast<std::uint64_t>(token) * hidden_size.value;
    const std::uint64_t token_stream_base = token_hidden_base * stream_count.value;
    const auto stream_divisor = static_cast<float>(stream_count.value);

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        float weighted_sum = 0.0F;

        for (std::uint32_t stream = 0; stream < stream_count.value; ++stream) {
            const std::uint64_t offset =
                token_stream_base + (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
            const float mix_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(mist::widened(mix_logits.elements[offset]))));
            const float normed_value = mist::widened(normed_streams.elements[offset]);

            weighted_sum = __fmaf_rn(mix_weight, normed_value, weighted_sum);
        }

        mixed_output[token_hidden_base + column] = __float2bfloat16_rn(__fdiv_rn(weighted_sum, stream_divisor));
    }
}
