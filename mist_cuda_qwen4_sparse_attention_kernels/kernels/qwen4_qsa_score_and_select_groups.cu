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
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t coalesced_index_heads = 4U;
constexpr std::uint32_t coalesced_index_head_dim = 128U;
constexpr std::uint32_t lanes_per_coalesced_group = coalesced_index_head_dim / bf16_per_uint4;
constexpr std::uint32_t lower_half_warp_mask = 0x0000FFFFU;
constexpr std::uint32_t upper_half_warp_mask = 0xFFFF0000U;

struct ScoredGroup {
    float score;
    std::uint32_t group_index;
};

struct GroupScoringContext {
    std::uint32_t page_table_offset;
    std::uint32_t groups_per_page;
    std::uint32_t page_stride_elements;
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
        (static_cast<std::uint64_t>(physical_page) * ctx.page_stride_elements) +
        (static_cast<std::uint64_t>(group_in_page) * ctx.index_head_dim);
    const bool aligned_vector_dim =
        (ctx.index_head_dim % bf16_per_uint4) == 0U &&
        (ctx.page_stride_elements % bf16_per_uint4) == 0U &&
        mist::is_uint4_aligned(ctx.compressed_key_pages);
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

__device__ inline float subwarp16_sum(float value, const std::uint32_t subwarp_mask)
{
#pragma unroll
    for (std::uint32_t delta = lanes_per_coalesced_group / 2U; delta > 0U; delta >>= 1U) {
        value = __fadd_rn(
            value,
            __shfl_xor_sync(
                subwarp_mask, value, static_cast<int>(delta), static_cast<int>(lanes_per_coalesced_group)));
    }
    return value;
}

__device__ inline void score_wave_coalesced_4x128(
    const GroupScoringContext& ctx,
    const __nv_bfloat16 (&query_shared)[mist::qsa_max_index_heads * mist::qsa_max_index_head_dim],
    const SelectionWaveBounds bounds,
    ScoredGroup (&merge_buffer)[selection_merge_size])
{
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t subwarp = tid / lanes_per_coalesced_group;
    const std::uint32_t sublane = tid % lanes_per_coalesced_group;
    const std::uint32_t subwarp_mask = ((subwarp & 1U) == 0U) ? lower_half_warp_mask : upper_half_warp_mask;
    const std::uint32_t subwarps_per_block = blockDim.x / lanes_per_coalesced_group;
    const std::uint32_t lane_col = sublane * bf16_per_uint4;
    const auto neg_inf = mist::Maximum::identity<float>();

    float query_regs[coalesced_index_heads][bf16_per_uint4];
#pragma unroll
    for (std::uint32_t head = 0U; head < coalesced_index_heads; ++head) {
        unpack_uint4_bf16(&query_shared[(head * coalesced_index_head_dim) + lane_col], query_regs[head]);
    }

    for (std::uint32_t local_idx = subwarp; local_idx < selection_wave_size; local_idx += subwarps_per_block) {
        const std::uint32_t group_index = bounds.wave_start + local_idx;

        if (group_index < bounds.complete_groups) {
            const std::uint32_t physical_page =
                ctx.page_tables[ctx.page_table_offset + (group_index / ctx.groups_per_page)];
            const std::uint32_t group_in_page = group_index % ctx.groups_per_page;
            const std::uint64_t key_base =
                (static_cast<std::uint64_t>(physical_page) * ctx.page_stride_elements) +
                (static_cast<std::uint64_t>(group_in_page) * coalesced_index_head_dim);

            float key_vals[bf16_per_uint4];
            unpack_uint4_bf16(&ctx.compressed_key_pages[key_base + lane_col], key_vals);

            float score_sum = 0.0F;
#pragma unroll
            for (const auto& query_head_regs : query_regs) {
                float partial = 0.0F;
#pragma unroll
                for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
                    partial = __fmaf_rn(query_head_regs[elem], key_vals[elem], partial);
                }
                const float dot = subwarp16_sum(partial, subwarp_mask);
                score_sum = __fadd_rn(score_sum, fmaxf(dot, 0.0F));
            }

            if (sublane == 0U) {
                merge_buffer[selection_wave_size + local_idx] =
                    ScoredGroup {__fdiv_rn(score_sum, ctx.score_divisor), group_index};
            }
        } else if (sublane == 0U) {
            merge_buffer[selection_wave_size + local_idx] = ScoredGroup {neg_inf, invalid_group_index};
        }
    }
}

__device__ inline void score_and_merge_wave(
    const GroupScoringContext& ctx,
    const __nv_bfloat16 (&query_shared)[mist::qsa_max_index_heads * mist::qsa_max_index_head_dim],
    const SelectionWaveBounds bounds,
    ScoredGroup (&merge_buffer)[selection_merge_size])
{
    const std::uint32_t tid = threadIdx.x;
    const auto neg_inf = mist::Maximum::identity<float>();
    const bool use_coalesced =
        ctx.index_n_heads == coalesced_index_heads &&
        ctx.index_head_dim == coalesced_index_head_dim &&
        (ctx.page_stride_elements % bf16_per_uint4) == 0U &&
        mist::is_uint4_aligned(ctx.compressed_key_pages);

    if (use_coalesced) {
        score_wave_coalesced_4x128(ctx, query_shared, bounds, merge_buffer);
    } else {
        for (std::uint32_t local_idx = tid; local_idx < selection_wave_size; local_idx += blockDim.x) {
            const std::uint32_t group_index = bounds.wave_start + local_idx;

            merge_buffer[selection_wave_size + local_idx] = group_index < bounds.complete_groups
                ? ScoredGroup {score_one_group(ctx, query_shared, group_index), group_index}
                : ScoredGroup {neg_inf, invalid_group_index};
        }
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
    const mist::QsaPageStrideElements compressed_key_page_stride_elements,
    const mist::TokenCount token_count,
    const mist::QsaSelectedGroupCounts<std::uint32_t> selected_group_counts,
    const mist::QsaSelectedGroupIndices<std::uint32_t> selected_group_indices,
    const mist::QsaKvPositionOffset kv_position_offset,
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
    const std::uint32_t position = token_positions.elements[token] + kv_position_offset.value;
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
        compressed_key_page_stride_elements.value,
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
