#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "widening.cuh"

namespace {

constexpr float injection_gain = 2.0F;

}

extern "C" __global__ void qwen4_hyper_stream_inject(
    const __nv_bfloat16* const hyper_input,
    const mist::HyperBlockOutput<const __nv_bfloat16> block_output,
    const mist::HyperInjectLogits<const __nv_bfloat16> inject_logits,
    const mist::HyperStreamCount stream_count,
    const mist::HyperHiddenSize hidden_size,
    const mist::TokenCount token_count,
    __nv_bfloat16* const hyper_output,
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
    const std::uint64_t inject_base = static_cast<std::uint64_t>(token) * stream_count.value;
    const auto stream_divisor = static_cast<float>(stream_count.value);

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        const float block_value = mist::widened(block_output.elements[token_hidden_base + column]);

        for (std::uint32_t stream = 0; stream < stream_count.value; ++stream) {
            const float scaled_logit = __fdiv_rn(mist::widened(inject_logits.elements[inject_base + stream]), stream_divisor);
            const float inject_weight = __fmul_rn(injection_gain, mist::sigmoid(scaled_logit));
            const std::uint64_t offset =
                token_stream_base + (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
            const float residual = mist::widened(hyper_input[offset]);

            hyper_output[offset] = __float2bfloat16_rn(__fmaf_rn(block_value, inject_weight, residual));
        }
    }
}
