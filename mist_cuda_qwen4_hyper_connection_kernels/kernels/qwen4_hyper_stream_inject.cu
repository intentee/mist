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

constexpr float injection_gain = 2.0F;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t max_fused_streams = 4U;
constexpr std::uint32_t inject_tokens_per_block = 4U;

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

__device__ inline float fma_dot_unpacked_uint4(
    const float (&lhs)[bf16_per_uint4],
    const __nv_bfloat16* const rhs_src,
    float acc)
{
    float rhs[bf16_per_uint4];
    unpack_uint4_bf16(rhs_src, rhs);

#pragma unroll
    for (std::size_t idx = 0U; idx < bf16_per_uint4; ++idx) {
        acc = __fmaf_rn(lhs[idx], rhs[idx], acc);
    }
    return acc;
}

__device__ inline void inject_unpacked_uint4_bf16(
    const __nv_bfloat16* const residual_src,
    const float (&block_vals)[bf16_per_uint4],
    const float inject_weight,
    __nv_bfloat16* const destination)
{
    float res_vals[bf16_per_uint4];
    unpack_uint4_bf16(residual_src, res_vals);

    std::uint32_t out_words[words_per_uint4] {};
#pragma unroll
    for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
        const float even = __fmaf_rn(block_vals[idx * 2U], inject_weight, res_vals[idx * 2U]);
        const float odd = __fmaf_rn(block_vals[(idx * 2U) + 1U], inject_weight, res_vals[(idx * 2U) + 1U]);
        out_words[idx] = mist::packed_bf16_pair(even, odd);
    }

    const uint4 packed {out_words[0], out_words[1], out_words[2], out_words[3]};
    std::memcpy(__builtin_assume_aligned(destination, sizeof(uint4)), &packed, sizeof(packed));
}

__device__ inline float inject_weight_of_sum(const float raw_sum, const mist::HyperStreamCount stream_count)
{
    const float raw_logit = mist::widened(__float2bfloat16_rn(raw_sum));
    const float scaled_logit = __fdiv_rn(raw_logit, static_cast<float>(stream_count.value));
    return __fmul_rn(injection_gain, mist::sigmoid(scaled_logit));
}

struct FusedInjectContext {
    const __nv_bfloat16* hyper_input {};
    const __nv_bfloat16* normed_streams {};
    const __nv_bfloat16* block_inject_weight {};
    const __nv_bfloat16* block_output {};
    __nv_bfloat16* hyper_output {};
    std::uint32_t stream_count {};
    std::uint32_t hidden_size {};
    std::uint32_t token {};
};

__device__ inline void run_fused_streams_inject(
    const FusedInjectContext& ctx,
    float (&shared_warp_sums)[max_fused_streams][mist::threads_per_warp + 1U])
{
    const std::uint32_t hyper_width = ctx.stream_count * ctx.hidden_size;
    const std::uint32_t hyper_vectors = hyper_width / bf16_per_uint4;
    const std::uint64_t token_stream_base = static_cast<std::uint64_t>(ctx.token) * hyper_width;
    float partial_dot[max_fused_streams] {};

    for (std::uint32_t vec = threadIdx.x; vec < hyper_vectors; vec += blockDim.x) {
        const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
        float normed_vals[bf16_per_uint4];
        unpack_uint4_bf16(&ctx.normed_streams[token_stream_base + col], normed_vals);

        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            const std::uint64_t weight_offset = (static_cast<std::uint64_t>(stream) * hyper_width) + col;
            partial_dot[stream] =
                fma_dot_unpacked_uint4(normed_vals, &ctx.block_inject_weight[weight_offset], partial_dot[stream]);
        }
    }

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t warp_count = blockDim.x / mist::threads_per_warp;

    for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
        const float sum = mist::warp_sum(partial_dot[stream]);
        if (lane == 0U) {
            shared_warp_sums[stream][warp] = sum;
        }
    }
    __syncthreads();

    if (warp == 0U) {
        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            const float block_total =
                mist::warp_sum(lane < warp_count ? shared_warp_sums[stream][lane] : 0.0F);
            if (lane == 0U) {
                shared_warp_sums[stream][mist::threads_per_warp] = block_total;
            }
        }
    }
    __syncthreads();

    float inject_weights[max_fused_streams] {};
    for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
        inject_weights[stream] = inject_weight_of_sum(
            shared_warp_sums[stream][mist::threads_per_warp], mist::HyperStreamCount {ctx.stream_count});
    }

    const std::uint64_t token_hidden_base = static_cast<std::uint64_t>(ctx.token) * ctx.hidden_size;
    const std::uint32_t hidden_vectors = ctx.hidden_size / bf16_per_uint4;

    for (std::uint32_t vec = threadIdx.x; vec < hidden_vectors; vec += blockDim.x) {
        const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
        float block_vals[bf16_per_uint4];
        unpack_uint4_bf16(&ctx.block_output[token_hidden_base + col], block_vals);

        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            const std::uint64_t stream_offset =
                token_stream_base + (static_cast<std::uint64_t>(stream) * ctx.hidden_size) + col;
            inject_unpacked_uint4_bf16(
                &ctx.hyper_input[stream_offset],
                block_vals,
                inject_weights[stream],
                &ctx.hyper_output[stream_offset]);
        }
    }
}

struct TiledInjectContext {
    const __nv_bfloat16* hyper_input {};
    const __nv_bfloat16* normed_streams {};
    const __nv_bfloat16* block_inject_weight {};
    const __nv_bfloat16* block_output {};
    __nv_bfloat16* hyper_output {};
    std::uint32_t stream_count {};
    std::uint32_t hidden_size {};
    std::uint32_t first_token {};
    std::uint32_t local_token_count {};
};

__device__ inline void accumulate_tiled_inject_dots(
    const TiledInjectContext& ctx,
    float (&partial_dot)[inject_tokens_per_block][max_fused_streams])
{
    const std::uint32_t hyper_width = ctx.stream_count * ctx.hidden_size;
    const std::uint32_t hyper_vectors = hyper_width / bf16_per_uint4;

    for (std::uint32_t vec = threadIdx.x; vec < hyper_vectors; vec += blockDim.x) {
        const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
        float normed_vals[inject_tokens_per_block][bf16_per_uint4];
        for (std::uint32_t tok_slot = 0U; tok_slot < ctx.local_token_count; ++tok_slot) {
            const std::uint64_t token_stream_base =
                (static_cast<std::uint64_t>(ctx.first_token) + tok_slot) * hyper_width;
            unpack_uint4_bf16(&ctx.normed_streams[token_stream_base + col], normed_vals[tok_slot]);
        }

        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            const std::uint64_t weight_offset = (static_cast<std::uint64_t>(stream) * hyper_width) + col;
            float weight_vals[bf16_per_uint4];
            unpack_uint4_bf16(&ctx.block_inject_weight[weight_offset], weight_vals);

            for (std::uint32_t tok_slot = 0U; tok_slot < ctx.local_token_count; ++tok_slot) {
                float acc = partial_dot[tok_slot][stream];
#pragma unroll
                for (std::size_t idx = 0U; idx < bf16_per_uint4; ++idx) {
                    acc = __fmaf_rn(normed_vals[tok_slot][idx], weight_vals[idx], acc);
                }
                partial_dot[tok_slot][stream] = acc;
            }
        }
    }
}

__device__ inline void reduce_tiled_inject_dots(
    const TiledInjectContext& ctx,
    const float (&partial_dot)[inject_tokens_per_block][max_fused_streams],
    float (&shared_warp_sums)[inject_tokens_per_block][max_fused_streams][mist::threads_per_warp + 1U])
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t warp_count = blockDim.x / mist::threads_per_warp;

    for (std::uint32_t tok_slot = 0U; tok_slot < ctx.local_token_count; ++tok_slot) {
        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            const float sum = mist::warp_sum(partial_dot[tok_slot][stream]);
            if (lane == 0U) {
                shared_warp_sums[tok_slot][stream][warp] = sum;
            }
        }
    }
    __syncthreads();

    if (warp == 0U) {
        for (std::uint32_t tok_slot = 0U; tok_slot < ctx.local_token_count; ++tok_slot) {
            for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
                const float block_total =
                    mist::warp_sum(lane < warp_count ? shared_warp_sums[tok_slot][stream][lane] : 0.0F);
                if (lane == 0U) {
                    shared_warp_sums[tok_slot][stream][mist::threads_per_warp] = block_total;
                }
            }
        }
    }
    __syncthreads();
}

__device__ inline void apply_tiled_stream_inject(
    const TiledInjectContext& ctx,
    const float (&shared_warp_sums)[inject_tokens_per_block][max_fused_streams][mist::threads_per_warp + 1U])
{
    const std::uint32_t hyper_width = ctx.stream_count * ctx.hidden_size;
    const std::uint32_t hidden_vectors = ctx.hidden_size / bf16_per_uint4;

    for (std::uint32_t tok_slot = 0U; tok_slot < ctx.local_token_count; ++tok_slot) {
        float inject_weights[max_fused_streams] {};
        for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
            inject_weights[stream] = inject_weight_of_sum(
                shared_warp_sums[tok_slot][stream][mist::threads_per_warp],
                mist::HyperStreamCount {ctx.stream_count});
        }

        const auto token_index = static_cast<std::uint64_t>(ctx.first_token) + tok_slot;
        const std::uint64_t token_stream_base = token_index * hyper_width;
        const std::uint64_t token_hidden_base = token_index * ctx.hidden_size;

        for (std::uint32_t vec = threadIdx.x; vec < hidden_vectors; vec += blockDim.x) {
            const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
            float block_vals[bf16_per_uint4];
            unpack_uint4_bf16(&ctx.block_output[token_hidden_base + col], block_vals);

            for (std::uint32_t stream = 0U; stream < ctx.stream_count; ++stream) {
                const std::uint64_t stream_offset =
                    token_stream_base + (static_cast<std::uint64_t>(stream) * ctx.hidden_size) + col;
                inject_unpacked_uint4_bf16(
                    &ctx.hyper_input[stream_offset],
                    block_vals,
                    inject_weights[stream],
                    &ctx.hyper_output[stream_offset]);
            }
        }
    }
}

__device__ inline void run_tiled_streams_inject(
    const TiledInjectContext& ctx,
    float (&shared_warp_sums)[inject_tokens_per_block][max_fused_streams][mist::threads_per_warp + 1U])
{
    float partial_dot[inject_tokens_per_block][max_fused_streams] {};
    accumulate_tiled_inject_dots(ctx, partial_dot);
    reduce_tiled_inject_dots(ctx, partial_dot, shared_warp_sums);
    apply_tiled_stream_inject(ctx, shared_warp_sums);
}

}

extern "C" __global__ void qwen4_hyper_stream_inject(
    const __nv_bfloat16* const hyper_input,
    const mist::HyperNormedStreams<const __nv_bfloat16> normed_streams,
    const mist::HyperBlockInjectWeight<const __nv_bfloat16> block_inject_weight,
    const mist::HyperBlockOutput<const __nv_bfloat16> block_output,
    const mist::HyperStreamCount stream_count,
    const mist::HyperHiddenSize hidden_size,
    const mist::TokenCount token_count,
    __nv_bfloat16* const hyper_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ float tiled_warp_sums[inject_tokens_per_block][max_fused_streams][mist::threads_per_warp + 1U];

    const bool all_buffers_aligned = mist::is_uint4_aligned(hyper_input) &&
        mist::is_uint4_aligned(normed_streams.elements) &&
        mist::is_uint4_aligned(block_inject_weight.elements) &&
        mist::is_uint4_aligned(block_output.elements) &&
        mist::is_uint4_aligned(hyper_output);

    if (gridDim.y == 1U && gridDim.x < token_count.value && stream_count.value <= max_fused_streams &&
        (hidden_size.value % bf16_per_uint4) == 0U && all_buffers_aligned) {
        const std::uint32_t first_token = blockIdx.x * inject_tokens_per_block;
        if (first_token >= token_count.value) {
            return;
        }
        const std::uint32_t remaining = token_count.value - first_token;
        const std::uint32_t local_token_count =
            remaining < inject_tokens_per_block ? remaining : inject_tokens_per_block;
        run_tiled_streams_inject(
            TiledInjectContext {
                hyper_input,
                normed_streams.elements,
                block_inject_weight.elements,
                block_output.elements,
                hyper_output,
                stream_count.value,
                hidden_size.value,
                first_token,
                local_token_count,
            },
            tiled_warp_sums);
        return;
    }

    const std::uint32_t token = blockIdx.x;
    if (token >= token_count.value) {
        return;
    }

    if (gridDim.y == 1U && stream_count.value <= max_fused_streams &&
        (hidden_size.value % bf16_per_uint4) == 0U && all_buffers_aligned) {
        run_fused_streams_inject(
            FusedInjectContext {
                hyper_input,
                normed_streams.elements,
                block_inject_weight.elements,
                block_output.elements,
                hyper_output,
                stream_count.value,
                hidden_size.value,
                token,
            },
            tiled_warp_sums[0]);
        return;
    }

    const std::uint32_t stream = blockIdx.y;
    if (stream >= stream_count.value) {
        return;
    }

    const std::uint32_t hyper_width = stream_count.value * hidden_size.value;
    const std::uint64_t token_stream_base = static_cast<std::uint64_t>(token) * hyper_width;
    const std::uint64_t weight_row_base = static_cast<std::uint64_t>(stream) * hyper_width;
    float partial_dot = 0.0F;

    if ((hyper_width % bf16_per_uint4) == 0U && mist::is_uint4_aligned(normed_streams.elements) &&
        mist::is_uint4_aligned(block_inject_weight.elements)) {
        const std::uint32_t hyper_vectors = hyper_width / bf16_per_uint4;
        for (std::uint32_t vec = threadIdx.x; vec < hyper_vectors; vec += blockDim.x) {
            const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
            float normed_vals[bf16_per_uint4];
            unpack_uint4_bf16(&normed_streams.elements[token_stream_base + col], normed_vals);
            partial_dot =
                fma_dot_unpacked_uint4(normed_vals, &block_inject_weight.elements[weight_row_base + col], partial_dot);
        }
    } else {
        for (std::uint32_t col = threadIdx.x; col < hyper_width; col += blockDim.x) {
            partial_dot = __fmaf_rn(
                mist::widened(normed_streams.elements[token_stream_base + col]),
                mist::widened(block_inject_weight.elements[weight_row_base + col]),
                partial_dot);
        }
    }

    const float inject_weight = inject_weight_of_sum(mist::block_sum(partial_dot, warp_sums), stream_count);

    const std::uint64_t token_hidden_base = static_cast<std::uint64_t>(token) * hidden_size.value;
    const std::uint64_t stream_hidden_base = token_stream_base + (static_cast<std::uint64_t>(stream) * hidden_size.value);

    if ((hidden_size.value % bf16_per_uint4) == 0U && mist::is_uint4_aligned(block_output.elements) &&
        mist::is_uint4_aligned(hyper_input) && mist::is_uint4_aligned(hyper_output)) {
        const std::uint32_t vector_count = hidden_size.value / bf16_per_uint4;
        for (std::uint32_t vec = threadIdx.x; vec < vector_count; vec += blockDim.x) {
            const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
            float block_vals[bf16_per_uint4];
            unpack_uint4_bf16(&block_output.elements[token_hidden_base + col], block_vals);
            inject_unpacked_uint4_bf16(
                &hyper_input[stream_hidden_base + col],
                block_vals,
                inject_weight,
                &hyper_output[stream_hidden_base + col]);
        }
    } else {
        for (std::uint32_t col = threadIdx.x; col < hidden_size.value; col += blockDim.x) {
            const float block_value = mist::widened(block_output.elements[token_hidden_base + col]);
            const float residual = mist::widened(hyper_input[stream_hidden_base + col]);
            hyper_output[stream_hidden_base + col] = __float2bfloat16_rn(__fmaf_rn(block_value, inject_weight, residual));
        }
    }
}
