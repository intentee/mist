#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "activations.cuh"
#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t attend_block_threads = 256U;
constexpr std::uint32_t attend_warps_per_block = attend_block_threads / mist::threads_per_warp;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t single_uint4_per_lane_head_dim = mist::threads_per_warp * bf16_per_uint4;
constexpr std::uint32_t max_elements_per_lane = mist::qsa_max_head_dim / mist::threads_per_warp;

struct WarpSoftmaxState {
    float running_max_score {};
    float running_exp_sum {};
    float weighted_values[max_elements_per_lane] {};
};

struct HeadIoRows {
    const __nv_bfloat16* query_row {};
    const __nv_bfloat16* gate_row {};
    __nv_bfloat16* output_row {};
};

struct WarpAttendContext {
    std::uint32_t warp_id {};
    std::uint32_t lane {};
    std::uint32_t page_table_offset {};
    std::uint32_t kv_head {};
    std::uint32_t kv_head_count {};
    std::uint32_t tokens_per_page {};
    std::uint32_t kv_page_stride_elements {};
    std::uint32_t head_dim {};
    std::uint32_t compress_ratio {};
    std::uint32_t query_position {};
    std::uint32_t first_valid_kv_position {};
    std::uint32_t selected_group_count {};
    std::uint64_t selected_group_indices_offset {};
    float attention_scale {};
    const std::uint32_t* page_tables {};
    const std::uint32_t* selected_group_indices {};
    const __nv_bfloat16* key_pages {};
    const __nv_bfloat16* value_pages {};
};

struct WarpMergeScratch {
    float max_scores[attend_warps_per_block] {};
    float exp_sums[attend_warps_per_block] {};
    float weighted_values[attend_warps_per_block][mist::qsa_max_head_dim] {};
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

__device__ inline std::uint64_t kv_token_element_offset(const WarpAttendContext& ctx, const std::uint32_t kv_position)
{
    const std::uint32_t physical_page = ctx.page_tables[ctx.page_table_offset + (kv_position / ctx.tokens_per_page)];
    const std::uint32_t slot_in_page = kv_position % ctx.tokens_per_page;
    return (static_cast<std::uint64_t>(physical_page) * ctx.kv_page_stride_elements) +
        (((static_cast<std::uint64_t>(ctx.kv_head) * ctx.tokens_per_page) + slot_in_page) * ctx.head_dim);
}

__device__ inline void attend_kv_token_vectorized(
    const WarpAttendContext& ctx,
    const float (&query_regs)[bf16_per_uint4],
    const std::uint64_t kv_element_offset,
    WarpSoftmaxState& state)
{
    const std::uint64_t lane_col_offset = static_cast<std::uint64_t>(ctx.lane) * bf16_per_uint4;
    float key_vals[bf16_per_uint4];
    unpack_uint4_bf16(&ctx.key_pages[kv_element_offset + lane_col_offset], key_vals);

    float partial_dot = 0.0F;
#pragma unroll
    for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
        partial_dot = __fmaf_rn(query_regs[elem], key_vals[elem], partial_dot);
    }

    const float score = __fmul_rn(mist::warp_sum(partial_dot), ctx.attention_scale);
    const float next_max = fmaxf(state.running_max_score, score);
    const float rescale = state.running_exp_sum == 0.0F ? 0.0F : expf(__fsub_rn(state.running_max_score, next_max));
    const float weight = expf(__fsub_rn(score, next_max));

    float value_vals[bf16_per_uint4];
    unpack_uint4_bf16(&ctx.value_pages[kv_element_offset + lane_col_offset], value_vals);

    state.running_exp_sum = __fmaf_rn(state.running_exp_sum, rescale, weight);
#pragma unroll
    for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
        state.weighted_values[elem] =
            __fmaf_rn(state.weighted_values[elem], rescale, __fmul_rn(weight, value_vals[elem]));
    }
    state.running_max_score = next_max;
}

struct KvTokenTarget {
    std::uint32_t kv_position;
    std::uint64_t kv_element_offset;
};

__device__ inline void attend_if_valid_vectorized(
    const WarpAttendContext& ctx,
    const float (&query_regs)[bf16_per_uint4],
    const KvTokenTarget target,
    WarpSoftmaxState& state)
{
    if (target.kv_position >= ctx.first_valid_kv_position) {
        attend_kv_token_vectorized(ctx, query_regs, target.kv_element_offset, state);
    }
}

__device__ inline void attend_kv_token_general(
    const WarpAttendContext& ctx,
    const float (&query_regs)[max_elements_per_lane],
    const std::uint64_t kv_element_offset,
    WarpSoftmaxState& state)
{
    float partial_dot = 0.0F;

#pragma unroll
    for (std::uint32_t elem = 0U; elem < max_elements_per_lane; ++elem) {
        const std::uint32_t col = ctx.lane + (elem * mist::threads_per_warp);
        if (col < ctx.head_dim) {
            partial_dot =
                __fmaf_rn(query_regs[elem], mist::widened(ctx.key_pages[kv_element_offset + col]), partial_dot);
        }
    }

    const float score = __fmul_rn(mist::warp_sum(partial_dot), ctx.attention_scale);
    const float next_max = fmaxf(state.running_max_score, score);
    const float rescale = state.running_exp_sum == 0.0F ? 0.0F : expf(__fsub_rn(state.running_max_score, next_max));
    const float weight = expf(__fsub_rn(score, next_max));

    state.running_exp_sum = __fmaf_rn(state.running_exp_sum, rescale, weight);
#pragma unroll
    for (std::uint32_t elem = 0U; elem < max_elements_per_lane; ++elem) {
        const std::uint32_t col = ctx.lane + (elem * mist::threads_per_warp);
        if (col < ctx.head_dim) {
            const float value_element = mist::widened(ctx.value_pages[kv_element_offset + col]);
            state.weighted_values[elem] =
                __fmaf_rn(state.weighted_values[elem], rescale, __fmul_rn(weight, value_element));
        }
    }
    state.running_max_score = next_max;
}

__device__ inline void attend_if_valid_general(
    const WarpAttendContext& ctx,
    const float (&query_regs)[max_elements_per_lane],
    const KvTokenTarget target,
    WarpSoftmaxState& state)
{
    if (target.kv_position >= ctx.first_valid_kv_position) {
        attend_kv_token_general(ctx, query_regs, target.kv_element_offset, state);
    }
}

__device__ inline void accumulate_warp_attention_vectorized(
    const WarpAttendContext& ctx,
    const HeadIoRows& rows,
    WarpMergeScratch& scratch)
{
    const std::uint32_t complete_groups = (ctx.query_position + 1U) / ctx.compress_ratio;
    const std::uint32_t tail_start = complete_groups * ctx.compress_ratio;
    const std::uint32_t tail_count = tail_start <= ctx.query_position ? (ctx.query_position - tail_start) + 1U : 0U;
    const std::uint32_t lane_col_base = ctx.lane * bf16_per_uint4;

    float query_regs[bf16_per_uint4];
    unpack_uint4_bf16(&rows.query_row[lane_col_base], query_regs);

    WarpSoftmaxState state {
        mist::Maximum::identity<float>(),
        0.0F,
        {},
    };
    const bool page_aligned_groups = (ctx.tokens_per_page % ctx.compress_ratio) == 0U;

    for (std::uint32_t idx = ctx.warp_id; idx < ctx.selected_group_count; idx += attend_warps_per_block) {
        const std::uint32_t group_start =
            ctx.selected_group_indices[ctx.selected_group_indices_offset + idx] * ctx.compress_ratio;
        if (page_aligned_groups) {
            const std::uint64_t group_base = kv_token_element_offset(ctx, group_start);
            for (std::uint32_t offset = 0U; offset < ctx.compress_ratio; ++offset) {
                attend_if_valid_vectorized(
                    ctx,
                    query_regs,
                    KvTokenTarget {
                        group_start + offset,
                        group_base + (static_cast<std::uint64_t>(offset) * ctx.head_dim),
                    },
                    state);
            }
        } else {
            for (std::uint32_t offset = 0U; offset < ctx.compress_ratio; ++offset) {
                attend_if_valid_vectorized(
                    ctx,
                    query_regs,
                    KvTokenTarget {
                        group_start + offset,
                        kv_token_element_offset(ctx, group_start + offset),
                    },
                    state);
            }
        }
    }

    if (tail_count > 0U && page_aligned_groups) {
        const std::uint64_t tail_base = kv_token_element_offset(ctx, tail_start);
        for (std::uint32_t offset = ctx.warp_id; offset < tail_count; offset += attend_warps_per_block) {
            attend_if_valid_vectorized(
                ctx,
                query_regs,
                KvTokenTarget {
                    tail_start + offset,
                    tail_base + (static_cast<std::uint64_t>(offset) * ctx.head_dim),
                },
                state);
        }
    } else {
        for (std::uint32_t offset = ctx.warp_id; offset < tail_count; offset += attend_warps_per_block) {
            attend_if_valid_vectorized(
                ctx,
                query_regs,
                KvTokenTarget {
                    tail_start + offset,
                    kv_token_element_offset(ctx, tail_start + offset),
                },
                state);
        }
    }

    if (ctx.lane == 0U) {
        scratch.max_scores[ctx.warp_id] = state.running_max_score;
        scratch.exp_sums[ctx.warp_id] = state.running_exp_sum;
    }
#pragma unroll
    for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
        scratch.weighted_values[ctx.warp_id][lane_col_base + elem] = state.weighted_values[elem];
    }
}

__device__ inline void accumulate_warp_attention_general(
    const WarpAttendContext& ctx,
    const HeadIoRows& rows,
    WarpMergeScratch& scratch)
{
    const std::uint32_t complete_groups = (ctx.query_position + 1U) / ctx.compress_ratio;
    const std::uint32_t tail_start = complete_groups * ctx.compress_ratio;
    const std::uint32_t tail_count = tail_start <= ctx.query_position ? (ctx.query_position - tail_start) + 1U : 0U;

    float query_regs[max_elements_per_lane] {};
#pragma unroll
    for (std::uint32_t elem = 0U; elem < max_elements_per_lane; ++elem) {
        const std::uint32_t col = ctx.lane + (elem * mist::threads_per_warp);
        if (col < ctx.head_dim) {
            query_regs[elem] = mist::widened(rows.query_row[col]);
        }
    }

    WarpSoftmaxState state {
        mist::Maximum::identity<float>(),
        0.0F,
        {},
    };
    const bool page_aligned_groups = (ctx.tokens_per_page % ctx.compress_ratio) == 0U;

    for (std::uint32_t idx = ctx.warp_id; idx < ctx.selected_group_count; idx += attend_warps_per_block) {
        const std::uint32_t group_start =
            ctx.selected_group_indices[ctx.selected_group_indices_offset + idx] * ctx.compress_ratio;
        if (page_aligned_groups) {
            const std::uint64_t group_base = kv_token_element_offset(ctx, group_start);
            for (std::uint32_t offset = 0U; offset < ctx.compress_ratio; ++offset) {
                attend_if_valid_general(
                    ctx,
                    query_regs,
                    KvTokenTarget {
                        group_start + offset,
                        group_base + (static_cast<std::uint64_t>(offset) * ctx.head_dim),
                    },
                    state);
            }
        } else {
            for (std::uint32_t offset = 0U; offset < ctx.compress_ratio; ++offset) {
                attend_if_valid_general(
                    ctx,
                    query_regs,
                    KvTokenTarget {
                        group_start + offset,
                        kv_token_element_offset(ctx, group_start + offset),
                    },
                    state);
            }
        }
    }

    if (tail_count > 0U && page_aligned_groups) {
        const std::uint64_t tail_base = kv_token_element_offset(ctx, tail_start);
        for (std::uint32_t offset = ctx.warp_id; offset < tail_count; offset += attend_warps_per_block) {
            attend_if_valid_general(
                ctx,
                query_regs,
                KvTokenTarget {
                    tail_start + offset,
                    tail_base + (static_cast<std::uint64_t>(offset) * ctx.head_dim),
                },
                state);
        }
    } else {
        for (std::uint32_t offset = ctx.warp_id; offset < tail_count; offset += attend_warps_per_block) {
            attend_if_valid_general(
                ctx,
                query_regs,
                KvTokenTarget {
                    tail_start + offset,
                    kv_token_element_offset(ctx, tail_start + offset),
                },
                state);
        }
    }

    if (ctx.lane == 0U) {
        scratch.max_scores[ctx.warp_id] = state.running_max_score;
        scratch.exp_sums[ctx.warp_id] = state.running_exp_sum;
    }
#pragma unroll
    for (std::uint32_t elem = 0U; elem < max_elements_per_lane; ++elem) {
        const std::uint32_t col = ctx.lane + (elem * mist::threads_per_warp);
        if (col < ctx.head_dim) {
            scratch.weighted_values[ctx.warp_id][col] = state.weighted_values[elem];
        }
    }
}

__device__ inline void merge_warps_gate_and_store(
    const WarpAttendContext& ctx,
    const HeadIoRows& rows,
    const WarpMergeScratch& scratch)
{
    const std::uint32_t col = threadIdx.x;
    if (col >= ctx.head_dim) {
        return;
    }

    float global_max = mist::Maximum::identity<float>();
    float nan_value = 0.0F;
    bool any_nan = false;
#pragma unroll
    for (std::uint32_t warp = 0U; warp < attend_warps_per_block; ++warp) {
        if (isnan(scratch.max_scores[warp])) {
            any_nan = true;
            nan_value = scratch.max_scores[warp];
        } else if (isnan(scratch.exp_sums[warp])) {
            any_nan = true;
            nan_value = scratch.exp_sums[warp];
        } else if (scratch.exp_sums[warp] > 0.0F) {
            global_max = fmaxf(global_max, scratch.max_scores[warp]);
        }
    }

    float total_sum = any_nan ? nan_value : 0.0F;
    float total_weighted = any_nan ? nan_value : 0.0F;
#pragma unroll
    for (std::uint32_t warp = 0U; warp < attend_warps_per_block; ++warp) {
        if (scratch.exp_sums[warp] > 0.0F) {
            const float scale = expf(__fsub_rn(scratch.max_scores[warp], global_max));
            total_sum = __fmaf_rn(scratch.exp_sums[warp], scale, total_sum);
            total_weighted = __fmaf_rn(scratch.weighted_values[warp][col], scale, total_weighted);
        }
    }

    const float attended = mist::widened(__float2bfloat16_rn(__fdiv_rn(total_weighted, total_sum)));
    const float gate_weight = mist::sigmoid(mist::widened(rows.gate_row[col]));
    rows.output_row[col] = __float2bfloat16_rn(__fmul_rn(attended, gate_weight));
}

}

extern "C" __global__ void __launch_bounds__(attend_block_threads) qwen4_qsa_sparse_attend_and_gate(
    const mist::QsaPreparedQueries<const __nv_bfloat16> prepared_queries,
    const mist::QsaGateOutput<const __nv_bfloat16> gate_rows,
    const mist::QsaKeyPages<const __nv_bfloat16> key_pages,
    const mist::QsaValuePages<const __nv_bfloat16> value_pages,
    const mist::QsaPageTables<const std::uint32_t> page_tables,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::QsaSelectedGroupCounts<const std::uint32_t> selected_group_counts,
    const mist::QsaSelectedGroupIndices<const std::uint32_t> selected_group_indices,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount kv_head_count,
    const mist::QsaHeadDim head_dim,
    const mist::QsaCompressRatio compress_ratio,
    const mist::QsaGroupBudget group_budget,
    const mist::TokensPerPage tokens_per_page,
    const mist::QsaPageStrideElements kv_page_stride_elements,
    const mist::TokenCount token_count,
    const mist::QsaAttentionOutput<__nv_bfloat16> attention_output,
    const mist::QsaKvPositionOffset kv_position_offset,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ WarpMergeScratch scratch;

    if (head_dim.value == 0U || head_dim.value > mist::qsa_max_head_dim ||
        kv_head_count.value == 0U || query_head_count.value < kv_head_count.value ||
        compress_ratio.value == 0U || tokens_per_page.value == 0U) {
        return;
    }

    const std::uint64_t total_heads = static_cast<std::uint64_t>(token_count.value) * query_head_count.value;
    const std::uint64_t linear_head = blockIdx.x;

    if (linear_head >= total_heads) {
        return;
    }

    const std::uint64_t token = linear_head / query_head_count.value;
    const auto query_head = static_cast<std::uint32_t>(linear_head % query_head_count.value);
    const std::uint32_t heads_per_kv = query_head_count.value / kv_head_count.value;
    const std::uint32_t kv_head = query_head / heads_per_kv;
    const std::uint64_t q_base = linear_head * head_dim.value;

    const WarpAttendContext context {
        threadIdx.x / mist::threads_per_warp,
        threadIdx.x % mist::threads_per_warp,
        token_page_table_offsets.elements[token],
        kv_head,
        kv_head_count.value,
        tokens_per_page.value,
        kv_page_stride_elements.value,
        head_dim.value,
        compress_ratio.value,
        token_positions.elements[token] + kv_position_offset.value,
        kv_position_offset.value,
        selected_group_counts.elements[token],
        token * group_budget.value,
        __fdiv_rn(1.0F, __fsqrt_rn(static_cast<float>(head_dim.value))),
        page_tables.elements,
        selected_group_indices.elements,
        key_pages.elements,
        value_pages.elements,
    };
    const HeadIoRows rows {
        &prepared_queries.elements[q_base],
        &gate_rows.elements[q_base],
        &attention_output.elements[q_base],
    };

    if (head_dim.value == single_uint4_per_lane_head_dim &&
        (kv_page_stride_elements.value % bf16_per_uint4) == 0U &&
        mist::is_uint4_aligned(rows.query_row) &&
        mist::is_uint4_aligned(key_pages.elements) && mist::is_uint4_aligned(value_pages.elements)) {
        accumulate_warp_attention_vectorized(context, rows, scratch);
    } else {
        accumulate_warp_attention_general(context, rows, scratch);
    }
    __syncthreads();
    merge_warps_gate_and_store(context, rows, scratch);
}
