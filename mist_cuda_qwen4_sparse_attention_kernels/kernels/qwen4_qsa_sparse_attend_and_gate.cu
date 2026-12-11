#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

struct OnlineSoftmaxState {
    float running_max;
    float running_sum;
    float weighted_value;
};

struct AttendKvContext {
    float query_element;
    std::uint32_t page_table_offset;
    std::uint32_t kv_head;
    std::uint32_t kv_head_count;
    std::uint32_t tokens_per_page;
    std::uint32_t head_dim;
    float attention_scale;
    std::uint32_t col;
    const std::uint32_t* page_tables;
    const __nv_bfloat16* key_pages;
    const __nv_bfloat16* value_pages;
};

__device__ inline void attend_one_kv_position(
    const AttendKvContext& ctx,
    const std::uint32_t kv_position,
    mist::BlockReductionScratch<float>& warp_sums,
    OnlineSoftmaxState& state)
{
    const std::uint32_t physical_page = ctx.page_tables[ctx.page_table_offset + (kv_position / ctx.tokens_per_page)];
    const std::uint32_t slot_in_page = kv_position % ctx.tokens_per_page;
    const std::uint64_t cell_base =
        ((((static_cast<std::uint64_t>(physical_page) * ctx.kv_head_count) + ctx.kv_head) * ctx.tokens_per_page) +
         slot_in_page) *
        ctx.head_dim;

    const float key_element = ctx.col < ctx.head_dim ? mist::widened(ctx.key_pages[cell_base + ctx.col]) : 0.0F;
    const float partial_dot = ctx.col < ctx.head_dim ? __fmul_rn(ctx.query_element, key_element) : 0.0F;
    const float score = __fmul_rn(mist::block_sum(partial_dot, warp_sums), ctx.attention_scale);

    const float next_max = fmaxf(state.running_max, score);
    const float rescale = expf(__fsub_rn(state.running_max, next_max));
    const float weight = expf(__fsub_rn(score, next_max));
    const float value_element = ctx.col < ctx.head_dim ? mist::widened(ctx.value_pages[cell_base + ctx.col]) : 0.0F;

    state.running_sum = __fmaf_rn(state.running_sum, rescale, weight);
    state.weighted_value = __fmaf_rn(state.weighted_value, rescale, __fmul_rn(weight, value_element));
    state.running_max = next_max;
}

}

extern "C" __global__ void qwen4_qsa_sparse_attend_and_gate(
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
    const mist::TokenCount token_count,
    const mist::QsaAttentionOutput<__nv_bfloat16> attention_output,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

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
    const std::uint32_t col = threadIdx.x;
    const std::uint64_t q_base = linear_head * head_dim.value;

    const float query_element = col < head_dim.value ? mist::widened(prepared_queries.elements[q_base + col]) : 0.0F;
    const float attention_scale = __fdiv_rn(1.0F, __fsqrt_rn(static_cast<float>(head_dim.value)));
    const std::uint32_t position = token_positions.elements[token];
    const std::uint32_t page_table_offset = token_page_table_offsets.elements[token];
    const std::uint32_t selected_count = selected_group_counts.elements[token];
    const std::uint64_t selected_base = token * group_budget.value;

    const AttendKvContext context {
        query_element,
        page_table_offset,
        kv_head,
        kv_head_count.value,
        tokens_per_page.value,
        head_dim.value,
        attention_scale,
        col,
        page_tables.elements,
        key_pages.elements,
        value_pages.elements,
    };
    OnlineSoftmaxState state {
        mist::Maximum::identity<float>(),
        0.0F,
        0.0F,
    };

    for (std::uint32_t idx = 0U; idx < selected_count; ++idx) {
        const std::uint32_t group_index = selected_group_indices.elements[selected_base + idx];
        const std::uint32_t group_start = group_index * compress_ratio.value;

        for (std::uint32_t offset = 0U; offset < compress_ratio.value; ++offset) {
            attend_one_kv_position(context, group_start + offset, warp_sums, state);
        }
    }

    const std::uint32_t complete_groups = (position + 1U) / compress_ratio.value;
    const std::uint32_t tail_start = complete_groups * compress_ratio.value;

    for (std::uint32_t kv_position = tail_start; kv_position <= position; ++kv_position) {
        attend_one_kv_position(context, kv_position, warp_sums, state);
    }

    if (col < head_dim.value) {
        const float attended = mist::widened(__float2bfloat16_rn(__fdiv_rn(state.weighted_value, state.running_sum)));
        const float gate_weight = mist::sigmoid(mist::widened(gate_rows.elements[q_base + col]));

        attention_output.elements[q_base + col] = __float2bfloat16_rn(__fmul_rn(attended, gate_weight));
    }
}
