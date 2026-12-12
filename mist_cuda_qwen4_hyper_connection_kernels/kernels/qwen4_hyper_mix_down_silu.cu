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
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t down_tokens_per_block = 4U;
constexpr std::uint32_t down_rows_per_block = 1U;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);

__device__ inline void unpack_uint4_bf16(const __nv_bfloat16* const source, float (&values)[bf16_per_uint4])
{
    uint4 raw {};
    std::memcpy(&raw, __builtin_assume_aligned(source, sizeof(uint4)), sizeof(raw));
    const std::uint32_t words[words_per_uint4] {raw.x, raw.y, raw.z, raw.w};

#pragma unroll
    for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
        values[idx * 2U] = mist::even_bf16_of_pair(words[idx]);
        values[(idx * 2U) + 1U] = mist::odd_bf16_of_pair(words[idx]);
    }
}

struct MixDownRowContext {
    const __nv_bfloat16* normed_streams {};
    const __nv_bfloat16* weight_row {};
    std::uint32_t first_token {};
    std::uint32_t active_tokens {};
    std::uint32_t input_column_count {};
    std::uint32_t lane {};
};

__device__ inline void accumulate_mix_down_vectorized(
    const MixDownRowContext& ctx,
    float (&acc)[down_tokens_per_block])
{
    const std::uint32_t vector_count = ctx.input_column_count / bf16_per_uint4;

    for (std::uint32_t vec = ctx.lane; vec < vector_count; vec += mist::threads_per_warp) {
        const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
        float weight_vals[bf16_per_uint4];
        unpack_uint4_bf16(&ctx.weight_row[col], weight_vals);

#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < down_tokens_per_block; ++token_slot) {
            if (token_slot < ctx.active_tokens) {
                const std::uint64_t input_base =
                    (static_cast<std::uint64_t>(ctx.first_token + token_slot) * ctx.input_column_count) + col;
                float input_vals[bf16_per_uint4];
                unpack_uint4_bf16(&ctx.normed_streams[input_base], input_vals);

#pragma unroll
                for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
                    acc[token_slot] = __fmaf_rn(input_vals[elem], weight_vals[elem], acc[token_slot]);
                }
            }
        }
    }
}

__device__ inline void accumulate_mix_down_general(
    const MixDownRowContext& ctx,
    float (&acc)[down_tokens_per_block])
{
    for (std::uint32_t col = ctx.lane; col < ctx.input_column_count; col += mist::threads_per_warp) {
        const float weight_val = mist::widened(ctx.weight_row[col]);

#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < down_tokens_per_block; ++token_slot) {
            if (token_slot < ctx.active_tokens) {
                const std::uint64_t input_base =
                    (static_cast<std::uint64_t>(ctx.first_token + token_slot) * ctx.input_column_count) + col;
                acc[token_slot] = __fmaf_rn(mist::widened(ctx.normed_streams[input_base]), weight_val, acc[token_slot]);
            }
        }
    }
}

}

extern "C" __global__ void qwen4_hyper_mix_down_silu(
    const mist::HyperNormedStreams<const __nv_bfloat16> normed_streams,
    const mist::HyperMixDownWeight<const __nv_bfloat16> mix_down_weight,
    const mist::HyperScaleFactor scale_factor,
    const mist::InputColumnCount input_column_count,
    const mist::HyperLowRank low_rank,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t first_token = blockIdx.x * down_tokens_per_block;
    const std::uint32_t warp_id = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t rank_row = (blockIdx.y * down_rows_per_block) + warp_id;

    if (first_token >= token_count.value || rank_row >= low_rank.value) {
        return;
    }

    const std::uint32_t remaining = token_count.value - first_token;
    const std::uint32_t active_tokens = remaining < down_tokens_per_block ? remaining : down_tokens_per_block;
    const MixDownRowContext ctx {
        normed_streams.elements,
        &mix_down_weight.elements[static_cast<std::uint64_t>(rank_row) * input_column_count.value],
        first_token,
        active_tokens,
        input_column_count.value,
        lane,
    };

    float acc[down_tokens_per_block] {};
    if ((input_column_count.value % bf16_per_uint4) == 0U &&
        mist::is_uint4_aligned(normed_streams.elements) &&
        mist::is_uint4_aligned(mix_down_weight.elements)) {
        accumulate_mix_down_vectorized(ctx, acc);
    } else {
        accumulate_mix_down_general(ctx, acc);
    }

#pragma unroll
    for (std::uint32_t token_slot = 0U; token_slot < down_tokens_per_block; ++token_slot) {
        const float sum = mist::warp_sum(acc[token_slot]);
        if (lane == 0U && token_slot < active_tokens) {
            const float projected_bf16 = mist::widened(__float2bfloat16_rn(sum));
            const float scaled = __fmul_rn(projected_bf16, scale_factor.value);
            const float activated = __fmul_rn(scaled, mist::sigmoid(scaled));
            const std::uint64_t out_offset =
                (static_cast<std::uint64_t>(first_token + token_slot) * low_rank.value) + rank_row;
            output_rows[out_offset] = __float2bfloat16_rn(activated);
        }
    }
}
