#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "activations.cuh"
#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);

__device__ inline void accumulate_stream_uint4(
    const mist::HyperMixLogits<const __nv_bfloat16> mix_logits,
    const mist::HyperNormedStreams<const __nv_bfloat16> normed_streams,
    const std::uint64_t offset,
    float (&weighted_sum)[bf16_per_uint4])
{
    uint4 logit_raw {};
    uint4 normed_raw {};
    std::memcpy(&logit_raw, __builtin_assume_aligned(&mix_logits.elements[offset], sizeof(uint4)), sizeof(logit_raw));
    std::memcpy(&normed_raw, __builtin_assume_aligned(&normed_streams.elements[offset], sizeof(uint4)), sizeof(normed_raw));
    const std::uint32_t logit_words[words_per_uint4] {logit_raw.x, logit_raw.y, logit_raw.z, logit_raw.w};
    const std::uint32_t normed_words[words_per_uint4] {normed_raw.x, normed_raw.y, normed_raw.z, normed_raw.w};

#pragma unroll
    for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
        const float even_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(mist::even_bf16_of_pair(logit_words[idx]))));
        const float odd_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(mist::odd_bf16_of_pair(logit_words[idx]))));
        weighted_sum[idx * 2U] = __fmaf_rn(even_weight, mist::even_bf16_of_pair(normed_words[idx]), weighted_sum[idx * 2U]);
        weighted_sum[(idx * 2U) + 1U] =
            __fmaf_rn(odd_weight, mist::odd_bf16_of_pair(normed_words[idx]), weighted_sum[(idx * 2U) + 1U]);
    }
}

}

extern "C" __global__ void qwen4_hyper_stream_mix_from_logits(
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

    if ((hidden_size.value % bf16_per_uint4) == 0U && mist::is_uint4_aligned(mix_logits.elements) &&
        mist::is_uint4_aligned(normed_streams.elements) && mist::is_uint4_aligned(mixed_output)) {
        const std::uint32_t vector_count = hidden_size.value / bf16_per_uint4;
        for (std::uint32_t vec = threadIdx.x; vec < vector_count; vec += blockDim.x) {
            const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
            float weighted_sum[bf16_per_uint4] {};

            for (std::uint32_t stream = 0U; stream < stream_count.value; ++stream) {
                const std::uint64_t offset =
                    token_stream_base + (static_cast<std::uint64_t>(stream) * hidden_size.value) + col;
                accumulate_stream_uint4(mix_logits, normed_streams, offset, weighted_sum);
            }

            std::uint32_t out_words[words_per_uint4] {};
#pragma unroll
            for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
                const float even = __fdiv_rn(weighted_sum[idx * 2U], stream_divisor);
                const float odd = __fdiv_rn(weighted_sum[(idx * 2U) + 1U], stream_divisor);
                out_words[idx] = mist::packed_bf16_pair(even, odd);
            }
            const uint4 packed {out_words[0], out_words[1], out_words[2], out_words[3]};
            std::memcpy(__builtin_assume_aligned(&mixed_output[token_hidden_base + col], sizeof(uint4)), &packed, sizeof(packed));
        }
        return;
    }

    for (std::uint32_t column = threadIdx.x; column < hidden_size.value; column += blockDim.x) {
        float weighted_sum = 0.0F;

        for (std::uint32_t stream = 0U; stream < stream_count.value; ++stream) {
            const std::uint64_t offset =
                token_stream_base + (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
            const float mix_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(mist::widened(mix_logits.elements[offset]))));
            const float normed_value = mist::widened(normed_streams.elements[offset]);

            weighted_sum = __fmaf_rn(mix_weight, normed_value, weighted_sum);
        }

        mixed_output[token_hidden_base + column] = __float2bfloat16_rn(__fdiv_rn(weighted_sum, stream_divisor));
    }
}
