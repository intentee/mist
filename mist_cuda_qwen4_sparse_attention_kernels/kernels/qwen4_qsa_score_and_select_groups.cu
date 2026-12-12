#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t selection_wave_size = mist::qsa_max_group_budget;
constexpr std::uint32_t selection_merge_size = selection_wave_size * 2U;
constexpr std::uint32_t invalid_group_index = 0xFFFFFFFFU;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);

struct ScoredGroup {
    float score;
    std::uint32_t group_index;
};

struct GroupScoringContext {
    std::uint32_t page_table_offset;
    std::uint32_t groups_per_page;
    std::uint32_t index_n_heads;
    std::uint32_t index_head_dim;
    float score_divisor;
    const std::uint32_t* page_tables;
    const __nv_bfloat16* compressed_key_pages;
};

__device__ inline bool better_group(const ScoredGroup challenger, const ScoredGroup incumbent)
{
    if (incumbent.group_index == invalid_group_index) {
        return challenger.group_index != invalid_group_index;
    }
    if (challenger.group_index == invalid_group_index) {
        return false;
    }
    return challenger.score > incumbent.score ||
        (challenger.score == incumbent.score && challenger.group_index < incumbent.group_index);
}

template <std::uint32_t Count>
__device__ inline void bitonic_sort_candidates(ScoredGroup (&items)[Count])
{
    const std::uint32_t tid = threadIdx.x;

    for (std::uint32_t size = 2U; size <= Count; size <<= 1U) {
        for (std::uint32_t stride = size >> 1U; stride > 0U; stride >>= 1U) {
            for (std::uint32_t idx = tid; idx < Count; idx += blockDim.x) {
                const std::uint32_t partner = idx ^ stride;

                if (partner > idx) {
                    const bool descending_direction = (idx & size) == 0U;
                    const ScoredGroup left = items[idx];
                    const ScoredGroup right = items[partner];
                    const bool should_swap = descending_direction ? better_group(right, left) : better_group(left, right);

                    if (should_swap) {
                        items[idx] = right;
                        items[partner] = left;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <std::uint32_t Count>
__device__ inline void bitonic_sort_indices_ascending(std::uint32_t (&indices)[Count])
{
    const std::uint32_t tid = threadIdx.x;

    for (std::uint32_t size = 2U; size <= Count; size <<= 1U) {
        for (std::uint32_t stride = size >> 1U; stride > 0U; stride >>= 1U) {
            for (std::uint32_t idx = tid; idx < Count; idx += blockDim.x) {
                const std::uint32_t partner = idx ^ stride;

                if (partner > idx) {
                    const bool ascending = (idx & size) == 0U;
                    const std::uint32_t left = indices[idx];
                    const std::uint32_t right = indices[partner];
                    const bool should_swap = ascending ? (left > right) : (left < right);

                    if (should_swap) {
                        indices[idx] = right;
                        indices[partner] = left;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline float dot_uint4_bf16(const __nv_bfloat16* const lhs, const __nv_bfloat16* const rhs)
{
    uint4 lhs_raw {};
    uint4 rhs_raw {};
    std::memcpy(&lhs_raw, __builtin_assume_aligned(lhs, sizeof(uint4)), sizeof(lhs_raw));
    std::memcpy(&rhs_raw, __builtin_assume_aligned(rhs, sizeof(uint4)), sizeof(rhs_raw));
    const std::uint32_t lhs_words[sizeof(uint4) / sizeof(std::uint32_t)] {lhs_raw.x, lhs_raw.y, lhs_raw.z, lhs_raw.w};
    const std::uint32_t rhs_words[sizeof(uint4) / sizeof(std::uint32_t)] {rhs_raw.x, rhs_raw.y, rhs_raw.z, rhs_raw.w};
    float sum = 0.0F;

#pragma unroll
    for (std::size_t idx = 0U; idx < sizeof(uint4) / sizeof(std::uint32_t); ++idx) {
        sum = __fmaf_rn(mist::even_bf16_of_pair(lhs_words[idx]), mist::even_bf16_of_pair(rhs_words[idx]), sum);
        sum = __fmaf_rn(mist::odd_bf16_of_pair(lhs_words[idx]), mist::odd_bf16_of_pair(rhs_words[idx]), sum);
    }

    return sum;
}

__device__ inline float score_one_group(
    const GroupScoringContext& ctx,
    const __nv_bfloat16 (&query_shared)[mist::qsa_max_index_heads * mist::qsa_max_index_head_dim],
    const std::uint32_t group_index)
{
    const std::uint32_t physical_page =
        ctx.page_tables[ctx.page_table_offset + (group_index / ctx.groups_per_page)];
    const std::uint32_t group_in_page = group_index % ctx.groups_per_page;
    const std::uint64_t key_base =
        ((static_cast<std::uint64_t>(physical_page) * ctx.groups_per_page) + group_in_page) *
        ctx.index_head_dim;
    const bool aligned_vector_dim =
        (ctx.index_head_dim % bf16_per_uint4) == 0U && mist::is_uint4_aligned(ctx.compressed_key_pages);
    float score_sum = 0.0F;

    for (std::uint32_t head = 0U; head < ctx.index_n_heads; ++head) {
        const std::uint32_t q_head_base = head * ctx.index_head_dim;
        float dot = 0.0F;

        if (aligned_vector_dim) {
            for (std::uint32_t col = 0U; col < ctx.index_head_dim; col += bf16_per_uint4) {
                dot = __fadd_rn(dot, dot_uint4_bf16(&query_shared[q_head_base + col], &ctx.compressed_key_pages[key_base + col]));
            }
        } else {
            for (std::uint32_t col = 0U; col < ctx.index_head_dim; ++col) {
                dot = __fmaf_rn(
                    mist::widened(query_shared[q_head_base + col]),
                    mist::widened(ctx.compressed_key_pages[key_base + col]),
                    dot);
            }
        }
        score_sum = __fadd_rn(score_sum, fmaxf(dot, 0.0F));
    }

    return __fdiv_rn(score_sum, ctx.score_divisor);
}

struct SelectionWaveBounds {
    std::uint32_t wave_start;
    std::uint32_t complete_groups;
    std::uint32_t bounded_budget;
};

__device__ inline void score_and_merge_wave(
    const GroupScoringContext& ctx,
    const __nv_bfloat16 (&query_shared)[mist::qsa_max_index_heads * mist::qsa_max_index_head_dim],
    const SelectionWaveBounds bounds,
    ScoredGroup (&merge_buffer)[selection_merge_size])
{
    const std::uint32_t tid = threadIdx.x;
    const auto neg_inf = mist::Maximum::identity<float>();

    for (std::uint32_t local_idx = tid; local_idx < selection_wave_size; local_idx += blockDim.x) {
        const std::uint32_t group_index = bounds.wave_start + local_idx;

        merge_buffer[selection_wave_size + local_idx] = group_index < bounds.complete_groups
            ? ScoredGroup {score_one_group(ctx, query_shared, group_index), group_index}
            : ScoredGroup {neg_inf, invalid_group_index};
    }
    __syncthreads();

    bitonic_sort_candidates(merge_buffer);

    for (std::uint32_t idx = tid; idx < selection_wave_size; idx += blockDim.x) {
        if (idx >= bounds.bounded_budget) {
            merge_buffer[idx] = ScoredGroup {neg_inf, invalid_group_index};
        }
    }
    __syncthreads();
}

}

extern "C" __global__ void qwen4_qsa_score_and_select_groups(
    const mist::QsaIndexedQueries<const __nv_bfloat16> indexed_queries,
    const mist::QsaCompressedKeyPages<const __nv_bfloat16> compressed_key_pages,
    const mist::QsaPageTables<const std::uint32_t> page_tables,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::QsaIndexHeadCount index_n_heads,
    const mist::QsaIndexHeadDim index_head_dim,
    const mist::QsaCompressRatio compress_ratio,
    const mist::QsaGroupBudget group_budget,
    const mist::QsaGroupsPerPage groups_per_page,
    const mist::TokenCount token_count,
    const mist::QsaSelectedGroupCounts<std::uint32_t> selected_group_counts,
    const mist::QsaSelectedGroupIndices<std::uint32_t> selected_group_indices,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ __align__(16) __nv_bfloat16 query_shared[mist::qsa_max_index_heads * mist::qsa_max_index_head_dim];
    __shared__ ScoredGroup merge_buffer[selection_merge_size];
    __shared__ std::uint32_t output_indices[selection_wave_size];

    const std::uint32_t token = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;

    if (token >= token_count.value || index_n_heads.value == 0U ||
        index_n_heads.value > mist::qsa_max_index_heads || index_head_dim.value == 0U ||
        index_head_dim.value > mist::qsa_max_index_head_dim || compress_ratio.value == 0U ||
        group_budget.value == 0U || group_budget.value > mist::qsa_max_group_budget ||
        groups_per_page.value == 0U) {
        return;
    }

    const std::uint32_t bounded_budget =
        group_budget.value < selection_wave_size ? group_budget.value : selection_wave_size;
    const std::uint32_t position = token_positions.elements[token];
    const std::uint32_t complete_groups = (position + 1U) / compress_ratio.value;
    const std::uint64_t output_base = static_cast<std::uint64_t>(token) * bounded_budget;

    if (complete_groups <= bounded_budget) {
        if (tid == 0U) {
            selected_group_counts.elements[token] = complete_groups;
        }
        for (std::uint32_t idx = tid; idx < complete_groups; idx += blockDim.x) {
            selected_group_indices.elements[output_base + idx] = idx;
        }
        return;
    }

    const std::uint32_t query_elements = index_n_heads.value * index_head_dim.value;
    const std::uint64_t query_base = static_cast<std::uint64_t>(token) * query_elements;

    for (std::uint32_t idx = tid; idx < query_elements; idx += blockDim.x) {
        query_shared[idx] = indexed_queries.elements[query_base + idx];
    }

    const auto neg_inf = mist::Maximum::identity<float>();
    for (std::uint32_t idx = tid; idx < selection_merge_size; idx += blockDim.x) {
        merge_buffer[idx] = ScoredGroup {neg_inf, invalid_group_index};
    }
    __syncthreads();

    const GroupScoringContext ctx {
        token_page_table_offsets.elements[token],
        groups_per_page.value,
        index_n_heads.value,
        index_head_dim.value,
        __fsqrt_rn(static_cast<float>(index_head_dim.value)),
        page_tables.elements,
        compressed_key_pages.elements,
    };

    for (std::uint32_t wave_start = 0U; wave_start < complete_groups; wave_start += selection_wave_size) {
        score_and_merge_wave(
            ctx,
            query_shared,
            SelectionWaveBounds {wave_start, complete_groups, bounded_budget},
            merge_buffer);
    }

    for (std::uint32_t idx = tid; idx < selection_wave_size; idx += blockDim.x) {
        output_indices[idx] = idx < bounded_budget ? merge_buffer[idx].group_index : invalid_group_index;
    }
    __syncthreads();

    bitonic_sort_indices_ascending(output_indices);

    if (tid == 0U) {
        selected_group_counts.elements[token] = bounded_budget;
    }
    for (std::uint32_t idx = tid; idx < bounded_budget && idx < selection_wave_size; idx += blockDim.x) {
        selected_group_indices.elements[output_base + idx] = output_indices[idx];
    }
}
