#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "mma_projection_tile.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t stream_mix_row_fragments = 2U;
constexpr std::uint32_t stream_mix_tile_rows = stream_mix_row_fragments * mist::mma_activation_rows_per_fragment;
constexpr std::uint32_t stream_mix_warps = 4U;
constexpr std::uint32_t stream_mix_threads = stream_mix_warps * mist::threads_per_warp;
constexpr std::uint32_t stream_mix_tile_columns = stream_mix_warps * mist::mma_output_columns_per_warp;
constexpr std::uint32_t stream_mix_k_group_columns = mist::Bf16MmaShortTileShape::k_group_input_columns;
constexpr std::uint32_t stream_mix_lane_columns = mist::Bf16MmaShortTileShape::k_group_input_columns_per_lane;
constexpr std::uint32_t stream_mix_staged_k_capacity = 256U;

struct StreamCount {
    std::uint32_t value;
};

struct HiddenSize {
    std::uint32_t value;
};

struct StreamMixInputRows {
    const __nv_bfloat16* elements;
};

struct StreamMixWeight {
    const __nv_bfloat16* elements;
};

struct StreamMixNormedStreams {
    const __nv_bfloat16* elements;
};

struct StreamMixGeometry {
    std::uint32_t first_row;
    std::uint32_t warp_first_column;
    std::uint32_t stream_count;
    std::uint32_t hidden_size;
    std::uint32_t low_rank;
    std::uint32_t row_count;
    std::uint32_t staged_k_padded;
};

__device__ inline mist::MmaLaneOperandWords load_bf16_operand_words_safe(
    const __nv_bfloat16* const row,
    const std::uint32_t k_col,
    const mist::InputColumnCount low_rank)
{
    if (k_col >= low_rank.value) {
        return mist::MmaLaneOperandWords {};
    }

    const __nv_bfloat16* const ptr = row + k_col;
    mist::MmaLaneOperandWords pair {};

    if (k_col + stream_mix_lane_columns <= low_rank.value) {
        std::memcpy(&pair, ptr, sizeof(pair));
        return pair;
    }

    __nv_bfloat16 tmp[stream_mix_lane_columns] {};

#pragma unroll
    for (std::uint32_t idx = 0U; idx < stream_mix_lane_columns; ++idx) {
        tmp[idx] = (k_col + idx < low_rank.value) ? ptr[idx] : __float2bfloat16_rn(0.0F);
    }

    std::memcpy(&pair, &tmp[0], sizeof(pair));

    return pair;
}

__device__ inline void stage_low_rank_inputs(
    const StreamMixInputRows input_rows,
    const StreamMixGeometry& geom,
    __nv_bfloat16 (&staged_inputs)[stream_mix_tile_rows][stream_mix_staged_k_capacity])
{
    const std::uint32_t total_elements = stream_mix_tile_rows * geom.staged_k_padded;

    for (std::uint32_t index = threadIdx.x; index < total_elements; index += stream_mix_threads) {
        const std::uint32_t local_row = index / geom.staged_k_padded;
        const std::uint32_t col = index % geom.staged_k_padded;
        const std::uint32_t global_row = geom.first_row + local_row;

        staged_inputs[local_row][col] = (global_row < geom.row_count && col < geom.low_rank)
            ? input_rows.elements[(static_cast<std::uint64_t>(global_row) * geom.low_rank) + col]
            : __float2bfloat16_rn(0.0F);
    }
}

__device__ inline void flush_segment_accumulators(
    float (&segment_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane],
    float (&logit_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
#pragma unroll
    for (std::uint32_t frag = 0U; frag < stream_mix_row_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            logit_acc[frag][acc] = __fadd_rn(logit_acc[frag][acc], segment_acc[frag][acc]);
            segment_acc[frag][acc] = 0.0F;
        }
    }
}

__device__ inline void accumulate_stream_logits(
    const StreamMixInputRows input_rows,
    const StreamMixWeight weight,
    const StreamMixGeometry& geom,
    const __nv_bfloat16 (&staged_inputs)[stream_mix_tile_rows][stream_mix_staged_k_capacity],
    const std::uint32_t stream_index,
    float (&logit_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t lane_in_quad = lane % mist::mma_lanes_per_quad;
    const std::uint32_t col_lo = geom.warp_first_column + quad;
    const std::uint32_t col_hi = col_lo + mist::mma_quads_per_warp;
    const std::uint64_t stream_weight_base = static_cast<std::uint64_t>(stream_index) * geom.hidden_size;
    const std::uint32_t clamped_col_lo = mist::lesser(col_lo, geom.hidden_size - 1U);
    const std::uint32_t clamped_col_hi = mist::lesser(col_hi, geom.hidden_size - 1U);
    const __nv_bfloat16* const weight_row_lo =
        weight.elements + ((stream_weight_base + clamped_col_lo) * geom.low_rank);
    const __nv_bfloat16* const weight_row_hi =
        weight.elements + ((stream_weight_base + clamped_col_hi) * geom.low_rank);
    const mist::InputColumnCount low_rank_arg {geom.low_rank};
    const mist::MmaChainSegmentation segments =
        mist::mma_chain_segmentation_of<stream_mix_k_group_columns>(low_rank_arg);
    float segment_acc[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};
    std::uint32_t next_segment_start = segments.k_groups_per_segment;

    for (std::uint32_t k_group = 0U; k_group < segments.k_group_count; ++k_group) {
        if (k_group == next_segment_start) {
            flush_segment_accumulators(segment_acc, logit_acc);
            next_segment_start += segments.k_groups_per_segment;
        }

        const std::uint32_t k_col = (k_group * stream_mix_k_group_columns) + (lane_in_quad * stream_mix_lane_columns);
        const mist::MmaLaneOperandWords w_lo = col_lo < geom.hidden_size
            ? load_bf16_operand_words_safe(weight_row_lo, k_col, low_rank_arg)
            : mist::MmaLaneOperandWords {};
        const mist::MmaLaneOperandWords w_hi = col_hi < geom.hidden_size
            ? load_bf16_operand_words_safe(weight_row_hi, k_col, low_rank_arg)
            : mist::MmaLaneOperandWords {};

#pragma unroll
        for (std::uint32_t frag = 0U; frag < stream_mix_row_fragments; ++frag) {
            const std::uint32_t frag_first_row = geom.first_row + (frag * mist::mma_activation_rows_per_fragment);

            if (frag_first_row < geom.row_count) {
                const std::uint32_t local_row = (frag * mist::mma_activation_rows_per_fragment) + quad;
                const std::uint32_t global_row = geom.first_row + local_row;
                mist::MmaLaneOperandWords in_words {};

                if (k_col + stream_mix_lane_columns <= geom.staged_k_padded) {
                    in_words = mist::mma_lane_operand_words(&staged_inputs[local_row][k_col]);
                } else if (global_row < geom.row_count) {
                    in_words = load_bf16_operand_words_safe(
                        input_rows.elements + (static_cast<std::uint64_t>(global_row) * geom.low_rank),
                        k_col,
                        low_rank_arg);
                }

                mist::multiply_accumulate_mma_k_group<mist::Bf16MmaShortTileShape>(w_lo, w_hi, in_words, segment_acc[frag]);
            }
        }
    }

    flush_segment_accumulators(segment_acc, logit_acc);
}

__device__ inline void fold_stream_mix(
    const StreamMixNormedStreams normed_streams,
    const StreamMixGeometry& geom,
    const std::uint32_t stream_index,
    const float (&logit_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane],
    float (&mixed_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t lane_first_row = (lane % mist::mma_lanes_per_quad) * 2U;

#pragma unroll
    for (std::uint32_t frag = 0U; frag < stream_mix_row_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            const std::uint32_t col = geom.warp_first_column + quad + ((acc / 2U) * mist::mma_quads_per_warp);
            const std::uint32_t row = geom.first_row + (frag * mist::mma_activation_rows_per_fragment) + lane_first_row + (acc % 2U);

            if (row < geom.row_count && col < geom.hidden_size) {
                const float logit_bf16 = mist::widened(__float2bfloat16_rn(logit_acc[frag][acc]));
                const float mix_weight = mist::widened(__float2bfloat16_rn(mist::sigmoid(logit_bf16)));
                const std::uint64_t normed_offset =
                    (((static_cast<std::uint64_t>(row) * geom.stream_count) + stream_index) * geom.hidden_size) + col;
                mixed_acc[frag][acc] =
                    __fmaf_rn(mix_weight, mist::widened(normed_streams.elements[normed_offset]), mixed_acc[frag][acc]);
            }
        }
    }
}

}

extern "C" __global__ void __launch_bounds__(stream_mix_threads) linear_stream_mix_mma_tiles(
    const StreamMixInputRows input_rows,
    const StreamMixWeight weight,
    const StreamMixNormedStreams normed_streams,
    const StreamCount stream_count,
    const HiddenSize hidden_size,
    const mist::InputColumnCount low_rank,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    __shared__ __align__(16) __nv_bfloat16 staged_inputs[stream_mix_tile_rows][stream_mix_staged_k_capacity];

    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t rounded_k =
        ((low_rank.value + stream_mix_k_group_columns - 1U) / stream_mix_k_group_columns) * stream_mix_k_group_columns;
    const StreamMixGeometry geom {
        blockIdx.x * stream_mix_tile_rows,
        (blockIdx.y * stream_mix_tile_columns) + (warp * mist::mma_output_columns_per_warp),
        stream_count.value,
        hidden_size.value,
        low_rank.value,
        row_count.value,
        mist::lesser(rounded_k, stream_mix_staged_k_capacity),
    };

    if (geom.first_row >= geom.row_count || (blockIdx.y * stream_mix_tile_columns) >= geom.hidden_size) {
        return;
    }

    stage_low_rank_inputs(input_rows, geom, staged_inputs);
    __syncthreads();

    float mixed_acc[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};

    for (std::uint32_t stream_index = 0U; stream_index < geom.stream_count; ++stream_index) {
        float logit_acc[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};
        accumulate_stream_logits(input_rows, weight, geom, staged_inputs, stream_index, logit_acc);
        fold_stream_mix(normed_streams, geom, stream_index, logit_acc, mixed_acc);
    }

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t lane_first_row = (lane % mist::mma_lanes_per_quad) * 2U;
    const auto stream_divisor = static_cast<float>(geom.stream_count);

#pragma unroll
    for (std::uint32_t frag = 0U; frag < stream_mix_row_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            const std::uint32_t col = geom.warp_first_column + quad + ((acc / 2U) * mist::mma_quads_per_warp);
            const std::uint32_t row = geom.first_row + (frag * mist::mma_activation_rows_per_fragment) + lane_first_row + (acc % 2U);

            if (row < geom.row_count && col < geom.hidden_size) {
                output_rows[(static_cast<std::uint64_t>(row) * geom.hidden_size) + col] =
                    __float2bfloat16_rn(__fdiv_rn(mixed_acc[frag][acc], stream_divisor));
            }
        }
    }
}
