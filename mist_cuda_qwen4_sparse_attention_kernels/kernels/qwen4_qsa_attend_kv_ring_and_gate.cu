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

struct RingAttendContext {
    std::uint32_t warp_id {};
    std::uint32_t lane {};
    std::uint32_t head_dim {};
    std::uint32_t ring_capacity {};
    std::uint32_t first_valid_kv_position {};
    std::uint32_t query_kv_position {};
    std::uint64_t slot_head_ring_base {};
    float attention_scale {};
    const __nv_bfloat16* key_ring {};
    const __nv_bfloat16* value_ring {};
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

__device__ inline std::uint64_t ring_element_offset(const RingAttendContext& ctx, const std::uint32_t kv_position)
{
    const std::uint32_t ring_index = kv_position % ctx.ring_capacity;
    return ctx.slot_head_ring_base + (static_cast<std::uint64_t>(ring_index) * ctx.head_dim);
}

__device__ inline void attend_ring_token_vectorized(
    const RingAttendContext& ctx,
    const float (&query_regs)[bf16_per_uint4],
    const std::uint64_t kv_element_offset,
    WarpSoftmaxState& state)
{
    const std::uint64_t lane_col_offset = static_cast<std::uint64_t>(ctx.lane) * bf16_per_uint4;
    float key_vals[bf16_per_uint4];
    unpack_uint4_bf16(&ctx.key_ring[kv_element_offset + lane_col_offset], key_vals);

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
    unpack_uint4_bf16(&ctx.value_ring[kv_element_offset + lane_col_offset], value_vals);

    state.running_exp_sum = __fmaf_rn(state.running_exp_sum, rescale, weight);
#pragma unroll
    for (std::uint32_t elem = 0U; elem < bf16_per_uint4; ++elem) {
        state.weighted_values[elem] =
            __fmaf_rn(state.weighted_values[elem], rescale, __fmul_rn(weight, value_vals[elem]));
    }
    state.running_max_score = next_max;
}

__device__ inline void attend_ring_token_general(
    const RingAttendContext& ctx,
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
                __fmaf_rn(query_regs[elem], mist::widened(ctx.key_ring[kv_element_offset + col]), partial_dot);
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
            const float value_element = mist::widened(ctx.value_ring[kv_element_offset + col]);
            state.weighted_values[elem] =
                __fmaf_rn(state.weighted_values[elem], rescale, __fmul_rn(weight, value_element));
        }
    }
    state.running_max_score = next_max;
}

__device__ inline void accumulate_ring_attention_vectorized(
    const RingAttendContext& ctx,
    const HeadIoRows& rows,
    WarpMergeScratch& scratch)
{
    const std::uint32_t lane_col_base = ctx.lane * bf16_per_uint4;
    float query_regs[bf16_per_uint4];
    unpack_uint4_bf16(&rows.query_row[lane_col_base], query_regs);

    WarpSoftmaxState state {
        mist::Maximum::identity<float>(),
        0.0F,
        {},
    };

    const std::uint32_t valid_token_count = (ctx.query_kv_position - ctx.first_valid_kv_position) + 1U;
    for (std::uint32_t step = ctx.warp_id; step < valid_token_count; step += attend_warps_per_block) {
        const std::uint32_t kv_pos = ctx.first_valid_kv_position + step;
        attend_ring_token_vectorized(ctx, query_regs, ring_element_offset(ctx, kv_pos), state);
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

__device__ inline void accumulate_ring_attention_general(
    const RingAttendContext& ctx,
    const HeadIoRows& rows,
    WarpMergeScratch& scratch)
{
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

    const std::uint32_t valid_token_count = (ctx.query_kv_position - ctx.first_valid_kv_position) + 1U;
    for (std::uint32_t step = ctx.warp_id; step < valid_token_count; step += attend_warps_per_block) {
        const std::uint32_t kv_pos = ctx.first_valid_kv_position + step;
        attend_ring_token_general(ctx, query_regs, ring_element_offset(ctx, kv_pos), state);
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
    const RingAttendContext& ctx,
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

extern "C" __global__ void __launch_bounds__(attend_block_threads) qwen4_qsa_attend_kv_ring_and_gate(
    const mist::QsaPreparedQueries<const __nv_bfloat16> prepared_queries,
    const mist::QsaGateOutput<const __nv_bfloat16> gate_rows,
    const mist::QsaKeyRing<const __nv_bfloat16> key_ring,
    const mist::QsaValueRing<const __nv_bfloat16> value_ring,
    const mist::QsaTokenSlots<const std::uint32_t> token_slots,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::QsaSlotMinValidKvPositions<const std::uint32_t> slot_min_valid_kv_positions,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount kv_head_count,
    const mist::QsaHeadDim head_dim,
    const mist::QsaKvRingCapacity ring_capacity,
    const mist::QsaKvRingEffectiveWindow effective_window,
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
        ring_capacity.value == 0U || effective_window.value == 0U ||
        effective_window.value > ring_capacity.value) {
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

    const std::uint32_t slot = token_slots.elements[token];
    const std::uint32_t query_kv_position = token_positions.elements[token] + kv_position_offset.value;
    const std::uint32_t window_floor = query_kv_position >= effective_window.value
        ? (query_kv_position + 1U) - effective_window.value
        : 0U;
    const std::uint32_t slot_min_valid_kv = slot_min_valid_kv_positions.elements[slot];
    std::uint32_t first_valid_kv_position = window_floor;
    if (kv_position_offset.value > first_valid_kv_position) {
        first_valid_kv_position = kv_position_offset.value;
    }
    if (slot_min_valid_kv > first_valid_kv_position) {
        first_valid_kv_position = slot_min_valid_kv;
    }
    if (first_valid_kv_position > query_kv_position) {
        first_valid_kv_position = query_kv_position;
    }

    const std::uint64_t slot_head_ring_base =
        ((static_cast<std::uint64_t>(slot) * kv_head_count.value) + kv_head) *
        ring_capacity.value * head_dim.value;

    const RingAttendContext context {
        threadIdx.x / mist::threads_per_warp,
        threadIdx.x % mist::threads_per_warp,
        head_dim.value,
        ring_capacity.value,
        first_valid_kv_position,
        query_kv_position,
        slot_head_ring_base,
        __fdiv_rn(1.0F, __fsqrt_rn(static_cast<float>(head_dim.value))),
        key_ring.elements,
        value_ring.elements,
    };
    const HeadIoRows rows {
        &prepared_queries.elements[q_base],
        &gate_rows.elements[q_base],
        &attention_output.elements[q_base],
    };

    if (head_dim.value == single_uint4_per_lane_head_dim &&
        mist::is_uint4_aligned(rows.query_row) &&
        mist::is_uint4_aligned(key_ring.elements) && mist::is_uint4_aligned(value_ring.elements)) {
        accumulate_ring_attention_vectorized(context, rows, scratch);
    } else {
        accumulate_ring_attention_general(context, rows, scratch);
    }
    __syncthreads();
    merge_warps_gate_and_store(context, rows, scratch);
}
