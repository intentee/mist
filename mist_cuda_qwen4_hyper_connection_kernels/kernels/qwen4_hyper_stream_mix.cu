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

constexpr std::uint32_t mix_tokens_per_block = 4U;
constexpr std::uint32_t mix_sub_warp_lanes = 8U;
constexpr std::uint32_t mix_columns_per_block = 16U;
constexpr std::uint32_t mix_max_shared_low_rank = 256U;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t sub_warp_vector_stride = mix_sub_warp_lanes * bf16_per_uint4;

__device__ inline float sub_warp_sum_8(float value)
{
#pragma unroll
    for (unsigned int mask = mix_sub_warp_lanes / 2U; mask > 0U; mask >>= 1U) {
        value = __fadd_rn(value, __shfl_xor_sync(mist::full_warp_mask, value, static_cast<int>(mask)));
    }
    return value;
}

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

struct MixUpDotContext {
    const __nv_bfloat16* weight_row {};
    const __nv_bfloat16* low_rank_rows {};
    std::uint32_t first_token {};
    std::uint32_t low_rank {};
    std::uint32_t active_tokens {};
    std::uint32_t sub_lane {};
};

__device__ inline void accumulate_stream_dot_vectorized(
    const MixUpDotContext& ctx,
    const float (&shared_low_rank)[mix_tokens_per_block][mix_max_shared_low_rank],
    float (&dot)[mix_tokens_per_block])
{
    for (std::uint32_t base = 0U; base < ctx.low_rank; base += sub_warp_vector_stride) {
        const std::uint32_t col = base + (ctx.sub_lane * bf16_per_uint4);
        float weight_vals[bf16_per_uint4];
        unpack_uint4_bf16(&ctx.weight_row[col], weight_vals);

#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < mix_tokens_per_block; ++token_slot) {
            if (token_slot < ctx.active_tokens) {
#pragma unroll
                for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
                    dot[token_slot] =
                        __fmaf_rn(shared_low_rank[token_slot][col + elem], weight_vals[elem], dot[token_slot]);
                }
            }
        }
    }
}

__device__ inline void accumulate_stream_dot_general(
    const MixUpDotContext& ctx,
    float (&dot)[mix_tokens_per_block])
{
    for (std::uint32_t rank = ctx.sub_lane; rank < ctx.low_rank; rank += mix_sub_warp_lanes) {
        const float weight_val = mist::widened(ctx.weight_row[rank]);
#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < mix_tokens_per_block; ++token_slot) {
            if (token_slot < ctx.active_tokens) {
                const std::uint64_t row_base = static_cast<std::uint64_t>(ctx.first_token + token_slot) * ctx.low_rank;
                dot[token_slot] =
                    __fmaf_rn(mist::widened(ctx.low_rank_rows[row_base + rank]), weight_val, dot[token_slot]);
            }
        }
    }
}

}

extern "C" __global__ void qwen4_hyper_stream_mix(
    const mist::HyperLowRankRows<const __nv_bfloat16> low_rank_rows,
    const mist::HyperMixUpWeight<const __nv_bfloat16> mix_up_weight,
    const mist::HyperNormedStreams<const __nv_bfloat16> normed_streams,
    const mist::HyperStreamCount stream_count,
    const mist::HyperHiddenSize hidden_size,
    const mist::HyperLowRank low_rank,
    const mist::TokenCount token_count,
    __nv_bfloat16* const mixed_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ float shared_low_rank[mix_tokens_per_block][mix_max_shared_low_rank];

    const std::uint32_t first_token = blockIdx.y * mix_tokens_per_block;
    if (first_token >= token_count.value) {
        return;
    }

    const std::uint32_t remaining = token_count.value - first_token;
    const std::uint32_t active_tokens = remaining < mix_tokens_per_block ? remaining : mix_tokens_per_block;
    const bool use_shared_vector = low_rank.value <= mix_max_shared_low_rank &&
        (low_rank.value % sub_warp_vector_stride) == 0U && mist::is_uint4_aligned(mix_up_weight.elements);

    if (use_shared_vector) {
        const std::uint32_t total_load = active_tokens * low_rank.value;
        for (std::uint32_t idx = threadIdx.x; idx < total_load; idx += blockDim.x) {
            const std::uint32_t token_slot = idx / low_rank.value;
            const std::uint32_t rank = idx % low_rank.value;
            const std::uint64_t src_offset = (static_cast<std::uint64_t>(first_token + token_slot) * low_rank.value) + rank;
            shared_low_rank[token_slot][rank] = mist::widened(low_rank_rows.elements[src_offset]);
        }
        __syncthreads();
    }

    const std::uint32_t col_in_block = threadIdx.x / mix_sub_warp_lanes;
    const std::uint32_t sub_lane = threadIdx.x % mix_sub_warp_lanes;
    const std::uint32_t column = (blockIdx.x * mix_columns_per_block) + col_in_block;

    if (column >= hidden_size.value) {
        return;
    }

    float weighted_sum[mix_tokens_per_block] {};
    const std::uint64_t token_stream_stride = static_cast<std::uint64_t>(stream_count.value) * hidden_size.value;

    for (std::uint32_t stream = 0U; stream < stream_count.value; ++stream) {
        const std::uint64_t weight_row_index = (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
        const __nv_bfloat16* const weight_row = &mix_up_weight.elements[weight_row_index * low_rank.value];
        float dot[mix_tokens_per_block] {};

        const MixUpDotContext dot_ctx {
            weight_row,
            low_rank_rows.elements,
            first_token,
            low_rank.value,
            active_tokens,
            sub_lane,
        };
        if (use_shared_vector) {
            accumulate_stream_dot_vectorized(dot_ctx, shared_low_rank, dot);
        } else {
            accumulate_stream_dot_general(dot_ctx, dot);
        }

#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < mix_tokens_per_block; ++token_slot) {
            const float reduced = sub_warp_sum_8(dot[token_slot]);
            if (sub_lane == 0U && token_slot < active_tokens) {
                const float logit_bf16 = mist::widened(__float2bfloat16_rn(reduced));
                const float mix_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(logit_bf16)));
                const std::uint64_t normed_offset =
                    (static_cast<std::uint64_t>(first_token + token_slot) * token_stream_stride) +
                    (static_cast<std::uint64_t>(stream) * hidden_size.value) + column;
                weighted_sum[token_slot] =
                    __fmaf_rn(mix_weight, mist::widened(normed_streams.elements[normed_offset]), weighted_sum[token_slot]);
            }
        }
    }

    if (sub_lane == 0U) {
        const auto stream_divisor = static_cast<float>(stream_count.value);
#pragma unroll
        for (std::uint32_t token_slot = 0U; token_slot < mix_tokens_per_block; ++token_slot) {
            if (token_slot < active_tokens) {
                const std::uint64_t out_offset =
                    (static_cast<std::uint64_t>(first_token + token_slot) * hidden_size.value) + column;
                mixed_output[out_offset] = __float2bfloat16_rn(__fdiv_rn(weighted_sum[token_slot], stream_divisor));
            }
        }
    }
}
