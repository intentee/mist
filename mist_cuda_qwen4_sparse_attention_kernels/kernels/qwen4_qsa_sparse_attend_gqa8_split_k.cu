#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_pipeline_primitives.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t gqa8_heads_per_kv = 8U;
constexpr std::uint32_t gqa8_head_dim = 256U;
constexpr std::uint32_t gqa8_compress_ratio = 4U;
constexpr std::uint32_t gqa8_split_k = 4U;
constexpr std::uint32_t gqa8_block_threads = gqa8_heads_per_kv * mist::threads_per_warp;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t stage_buffer_count = 2U;
constexpr std::uint32_t split_k_stride = gqa8_head_dim + 4U;
constexpr std::uint32_t split_k_max_offset = gqa8_head_dim;
constexpr std::uint32_t split_k_sum_offset = gqa8_head_dim + 1U;
constexpr std::uint32_t kv_stage_threads = gqa8_compress_ratio * mist::threads_per_warp;

struct alignas(sizeof(uint4)) KvGroupStage {
    __nv_bfloat16 keys[gqa8_compress_ratio][gqa8_head_dim];
    __nv_bfloat16 values[gqa8_compress_ratio][gqa8_head_dim];
};

struct KvGroupSpan {
    std::uint32_t first_kv_position;
    std::uint32_t token_count_in_group;
};

struct WarpSoftmaxState {
    float running_max_score;
    float running_exp_sum;
    float weighted_values[bf16_per_uint4];
};

struct Gqa8SplitContext {
    std::uint32_t warp_id;
    std::uint32_t lane;
    std::uint32_t split_id;
    std::uint32_t page_table_offset;
    std::uint32_t kv_head;
    std::uint32_t kv_head_count;
    std::uint32_t tokens_per_page;
    std::uint32_t kv_page_stride_elements;
    std::uint32_t query_position;
    std::uint32_t first_valid_kv_position;
    std::uint32_t selected_group_count;
    std::uint64_t selected_group_indices_offset;
    float attention_scale;
    bool page_aligned_groups;
    const std::uint32_t* page_tables;
    const std::uint32_t* selected_group_indices;
    const __nv_bfloat16* key_pages;
    const __nv_bfloat16* value_pages;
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

__device__ inline std::uint64_t kv_token_element_offset(const Gqa8SplitContext& ctx, const std::uint32_t kv_position)
{
    const std::uint32_t physical_page = ctx.page_tables[ctx.page_table_offset + (kv_position / ctx.tokens_per_page)];
    const std::uint32_t slot_in_page = kv_position % ctx.tokens_per_page;
    return (static_cast<std::uint64_t>(physical_page) * ctx.kv_page_stride_elements) +
        (((static_cast<std::uint64_t>(ctx.kv_head) * ctx.tokens_per_page) + slot_in_page) * gqa8_head_dim);
}

__device__ inline void stage_kv_tokens_async(
    KvGroupStage& stage,
    const Gqa8SplitContext& ctx,
    const KvGroupSpan span)
{
    const std::uint32_t tid = threadIdx.x;
    const bool is_value_half = tid >= kv_stage_threads;
    const std::uint32_t half_tid = is_value_half ? (tid - kv_stage_threads) : tid;
    const std::uint32_t tok = half_tid / mist::threads_per_warp;
    const std::uint32_t col = (half_tid % mist::threads_per_warp) * bf16_per_uint4;

    if (tok >= span.token_count_in_group) {
        return;
    }

    const std::uint64_t kv_offset = ctx.page_aligned_groups
        ? kv_token_element_offset(ctx, span.first_kv_position) + (static_cast<std::uint64_t>(tok) * gqa8_head_dim)
        : kv_token_element_offset(ctx, span.first_kv_position + tok);

    if (is_value_half) {
        __pipeline_memcpy_async(&stage.values[tok][col], &ctx.value_pages[kv_offset + col], sizeof(uint4));
    } else {
        __pipeline_memcpy_async(&stage.keys[tok][col], &ctx.key_pages[kv_offset + col], sizeof(uint4));
    }
}

__device__ inline void attend_staged_tokens(
    const KvGroupStage& stage,
    const Gqa8SplitContext& ctx,
    const KvGroupSpan span,
    const float (&query_regs)[bf16_per_uint4],
    WarpSoftmaxState& state)
{
    const std::uint32_t lane_col_base = ctx.lane * bf16_per_uint4;

    for (std::uint32_t tok = 0U; tok < span.token_count_in_group; ++tok) {
        if (span.first_kv_position + tok < ctx.first_valid_kv_position) {
            continue;
        }
        float key_vals[bf16_per_uint4];
        unpack_uint4_bf16(&stage.keys[tok][lane_col_base], key_vals);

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
        unpack_uint4_bf16(&stage.values[tok][lane_col_base], value_vals);

        state.running_exp_sum = __fmaf_rn(state.running_exp_sum, rescale, weight);
#pragma unroll
        for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
            state.weighted_values[elem] =
                __fmaf_rn(state.weighted_values[elem], rescale, __fmul_rn(weight, value_vals[elem]));
        }
        state.running_max_score = next_max;
    }
}

__device__ inline void run_split_groups(
    KvGroupStage (&stages)[stage_buffer_count],
    const Gqa8SplitContext& ctx,
    const float (&query_regs)[bf16_per_uint4],
    WarpSoftmaxState& state)
{
    const std::uint32_t my_group_count = ctx.selected_group_count > ctx.split_id
        ? ((ctx.selected_group_count - 1U - ctx.split_id) / gqa8_split_k) + 1U
        : 0U;

    if (my_group_count == 0U) {
        return;
    }

    std::uint32_t current_group_start =
        ctx.selected_group_indices[ctx.selected_group_indices_offset + ctx.split_id] * gqa8_compress_ratio;
    stage_kv_tokens_async(stages[0], ctx, KvGroupSpan {current_group_start, gqa8_compress_ratio});
    __pipeline_commit();

    for (std::uint32_t step = 0U; step < my_group_count; ++step) {
        std::uint32_t next_group_start = 0U;
        if (step + 1U < my_group_count) {
            const std::uint32_t next_idx = ctx.split_id + ((step + 1U) * gqa8_split_k);
            next_group_start =
                ctx.selected_group_indices[ctx.selected_group_indices_offset + next_idx] * gqa8_compress_ratio;
            stage_kv_tokens_async(
                stages[(step + 1U) & 1U], ctx, KvGroupSpan {next_group_start, gqa8_compress_ratio});
            __pipeline_commit();
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }

        __syncthreads();
        attend_staged_tokens(
            stages[step & 1U], ctx, KvGroupSpan {current_group_start, gqa8_compress_ratio}, query_regs, state);
        __syncthreads();
        current_group_start = next_group_start;
    }
}

__device__ inline void store_split_state(
    const WarpSoftmaxState& state,
    const std::uint32_t lane,
    float* const split_out)
{
    const std::uint32_t lane_col_base = lane * bf16_per_uint4;
    const float4 lower_half {
        state.weighted_values[0], state.weighted_values[1], state.weighted_values[2], state.weighted_values[3]};
    const float4 upper_half {
        state.weighted_values[4], state.weighted_values[5], state.weighted_values[6], state.weighted_values[7]};

    std::memcpy(__builtin_assume_aligned(&split_out[lane_col_base], sizeof(float4)), &lower_half, sizeof(lower_half));
    std::memcpy(
        __builtin_assume_aligned(&split_out[lane_col_base + 4U], sizeof(float4)), &upper_half, sizeof(upper_half));

    if (lane == 0U) {
        split_out[split_k_max_offset] = state.running_max_score;
        split_out[split_k_sum_offset] = state.running_exp_sum;
    }
}

}

extern "C" __global__ void __launch_bounds__(gqa8_block_threads) qwen4_qsa_sparse_attend_gqa8_split_k(
    const mist::QsaPreparedQueries<const __nv_bfloat16> prepared_queries,
    const mist::QsaKeyPages<const __nv_bfloat16> key_pages,
    const mist::QsaValuePages<const __nv_bfloat16> value_pages,
    const mist::QsaPageTables<const std::uint32_t> page_tables,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::QsaSelectedGroupCounts<const std::uint32_t> selected_group_counts,
    const mist::QsaSelectedGroupIndices<const std::uint32_t> selected_group_indices,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount kv_head_count,
    const mist::QsaGroupBudget group_budget,
    const mist::TokensPerPage tokens_per_page,
    const mist::QsaPageStrideElements kv_page_stride_elements,
    const mist::TokenCount token_count,
    float* const split_k_scratch,
    const mist::QsaKvPositionOffset kv_position_offset,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ KvGroupStage stages[stage_buffer_count];

    const std::uint32_t split_id = blockIdx.y;
    const std::uint64_t total_kv_blocks = static_cast<std::uint64_t>(token_count.value) * kv_head_count.value;
    const std::uint64_t linear_kv = blockIdx.x;

    if (linear_kv >= total_kv_blocks || split_id >= gqa8_split_k || kv_head_count.value == 0U ||
        tokens_per_page.value == 0U) {
        return;
    }

    const std::uint64_t token = linear_kv / kv_head_count.value;
    const auto kv_head = static_cast<std::uint32_t>(linear_kv % kv_head_count.value);
    const std::uint32_t warp_id = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t query_head = (kv_head * gqa8_heads_per_kv) + warp_id;
    const std::uint64_t linear_q_head = (token * query_head_count.value) + query_head;

    float query_regs[bf16_per_uint4];
    unpack_uint4_bf16(
        &prepared_queries.elements[(linear_q_head * gqa8_head_dim) + (static_cast<std::uint64_t>(lane) * bf16_per_uint4)],
        query_regs);

    const Gqa8SplitContext ctx {
        warp_id,
        lane,
        split_id,
        token_page_table_offsets.elements[token],
        kv_head,
        kv_head_count.value,
        tokens_per_page.value,
        kv_page_stride_elements.value,
        token_positions.elements[token] + kv_position_offset.value,
        kv_position_offset.value,
        selected_group_counts.elements[token],
        token * group_budget.value,
        __fdiv_rn(1.0F, __fsqrt_rn(static_cast<float>(gqa8_head_dim))),
        (tokens_per_page.value % gqa8_compress_ratio) == 0U,
        page_tables.elements,
        selected_group_indices.elements,
        key_pages.elements,
        value_pages.elements,
    };

    WarpSoftmaxState state {
        mist::Maximum::identity<float>(),
        0.0F,
        {},
    };

    run_split_groups(stages, ctx, query_regs, state);

    if (split_id == 0U) {
        const std::uint32_t complete_groups = (ctx.query_position + 1U) / gqa8_compress_ratio;
        const std::uint32_t tail_start = complete_groups * gqa8_compress_ratio;
        const std::uint32_t tail_count = tail_start <= ctx.query_position ? (ctx.query_position - tail_start) + 1U : 0U;

        if (tail_count > 0U) {
            const KvGroupSpan tail_span {tail_start, tail_count};
            stage_kv_tokens_async(stages[0], ctx, tail_span);
            __pipeline_commit();
            __pipeline_wait_prior(0);
            __syncthreads();
            attend_staged_tokens(stages[0], ctx, tail_span, query_regs, state);
        }
    }

    const std::uint64_t split_offset = ((linear_q_head * gqa8_split_k) + split_id) * split_k_stride;
    store_split_state(state, lane, &split_k_scratch[split_offset]);
}
