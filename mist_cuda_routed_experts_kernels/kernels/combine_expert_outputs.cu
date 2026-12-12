#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "kernel_arguments.cuh"
#include "mixture_of_experts.cuh"

namespace {

constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);

struct CombineTokenContext {
    const float* routing_weights;
    const std::uint32_t* grouped_row_indices;
    const __nv_bfloat16* expert_output_rows;
    __nv_bfloat16* output_rows;
    std::uint32_t experts_per_token;
    std::uint32_t column_count;
    std::uint64_t first_assignment;
    std::uint64_t token_row;
    bool use_cached_routing;
};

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

__device__ inline void pack_uint4_bf16(const float (&values)[bf16_per_uint4], __nv_bfloat16* const destination)
{
    const uint4 packed {
        mist::packed_bf16_pair(values[0], values[1]),
        mist::packed_bf16_pair(values[2], values[3]),
        mist::packed_bf16_pair(values[4], values[5]),
        mist::packed_bf16_pair(values[6], values[7]),
    };

    std::memcpy(__builtin_assume_aligned(destination, sizeof(uint4)), &packed, sizeof(packed));
}

__device__ inline void combine_vectorized_columns(
    const CombineTokenContext& ctx,
    const float (&cached_weights)[mist::max_experts_per_token],
    const std::uint64_t (&cached_row_bases)[mist::max_experts_per_token])
{
    const std::uint32_t vector_count = ctx.column_count / bf16_per_uint4;

    for (std::uint32_t vector_index = threadIdx.x; vector_index < vector_count; vector_index += blockDim.x) {
        const std::uint64_t column_offset = static_cast<std::uint64_t>(vector_index) * bf16_per_uint4;
        float sums[bf16_per_uint4] {};

        for (std::uint32_t rank = 0U; rank < ctx.experts_per_token; ++rank) {
            const float weight = cached_weights[rank];
            float values[bf16_per_uint4];
            unpack_uint4_bf16(&ctx.expert_output_rows[cached_row_bases[rank] + column_offset], values);

#pragma unroll
            for (std::uint32_t element = 0U; element < bf16_per_uint4; ++element) {
                sums[element] = __fmaf_rn(weight, values[element], sums[element]);
            }
        }

        pack_uint4_bf16(sums, &ctx.output_rows[ctx.token_row + column_offset]);
    }
}

__device__ inline void combine_scalar_columns(
    const CombineTokenContext& ctx,
    const float (&cached_weights)[mist::max_experts_per_token],
    const std::uint64_t (&cached_row_bases)[mist::max_experts_per_token])
{
    for (std::uint32_t column = threadIdx.x; column < ctx.column_count; column += blockDim.x) {
        float sum = 0.0F;

        for (std::uint32_t rank = 0U; rank < ctx.experts_per_token; ++rank) {
            const float weight = ctx.use_cached_routing
                ? cached_weights[rank]
                : ctx.routing_weights[ctx.first_assignment + rank];
            const std::uint64_t expert_row_base = ctx.use_cached_routing
                ? cached_row_bases[rank]
                : static_cast<std::uint64_t>(ctx.grouped_row_indices[ctx.first_assignment + rank]) * ctx.column_count;

            sum = __fmaf_rn(weight, __bfloat162float(ctx.expert_output_rows[expert_row_base + column]), sum);
        }

        ctx.output_rows[ctx.token_row + column] = __float2bfloat16_rn(sum);
    }
}

}

extern "C" __global__ void combine_expert_outputs(
    const mist::TokenExpertRoutingWeights<const float> token_expert_routing_weights,
    const mist::AssignmentGroupedRowIndices<const std::uint32_t> assignment_grouped_row_indices,
    const mist::ExpertOutputRows<const __nv_bfloat16> expert_output_rows,
    const mist::ExpertsPerToken experts_per_token,
    const mist::ColumnCount column_count,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const std::uint64_t first_assignment = static_cast<std::uint64_t>(token) * experts_per_token.value;
    const std::uint64_t token_row = static_cast<std::uint64_t>(token) * column_count.value;

    __shared__ float cached_weights[mist::max_experts_per_token];
    __shared__ std::uint64_t cached_row_bases[mist::max_experts_per_token];
    const bool use_cached_routing = experts_per_token.value <= mist::max_experts_per_token;

    if (use_cached_routing) {
        for (std::uint32_t rank = threadIdx.x; rank < experts_per_token.value; rank += blockDim.x) {
            const std::uint64_t assignment = first_assignment + rank;

            cached_weights[rank] = token_expert_routing_weights.elements[assignment];
            cached_row_bases[rank] =
                static_cast<std::uint64_t>(assignment_grouped_row_indices.elements[assignment]) * column_count.value;
        }
        __syncthreads();
    }

    const CombineTokenContext ctx {
        token_expert_routing_weights.elements,
        assignment_grouped_row_indices.elements,
        expert_output_rows.elements,
        output_rows,
        experts_per_token.value,
        column_count.value,
        first_assignment,
        token_row,
        use_cached_routing,
    };
    const bool vector_aligned =
        use_cached_routing &&
        (column_count.value % bf16_per_uint4 == 0U) &&
        mist::is_uint4_aligned(expert_output_rows.elements) &&
        mist::is_uint4_aligned(output_rows);

    if (vector_aligned) {
        combine_vectorized_columns(ctx, cached_weights, cached_row_bases);
    } else {
        combine_scalar_columns(ctx, cached_weights, cached_row_bases);
    }
}
