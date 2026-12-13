#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "activations.cuh"
#include "bf16_pairs.cuh"
#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "mma_projection_tile.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t stream_mix_row_fragments = 8U;
constexpr std::uint32_t stream_mix_tile_rows = stream_mix_row_fragments * mist::mma_activation_rows_per_fragment;
constexpr std::uint32_t stream_mix_warps = 4U;
constexpr std::uint32_t stream_mix_threads = stream_mix_warps * mist::threads_per_warp;
constexpr std::uint32_t stream_mix_tile_columns = mist::mma_output_columns_per_warp;
constexpr std::uint32_t stream_mix_k_group_columns = mist::Bf16MmaShortTileShape::k_group_input_columns;
constexpr std::uint32_t stream_mix_lane_columns = mist::Bf16MmaShortTileShape::k_group_input_columns_per_lane;
constexpr std::uint32_t stream_mix_staged_k_capacity = 256U;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);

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
    std::uint32_t active_rows;
    std::uint32_t active_fragments;
    std::uint32_t first_column;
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
    const bool aligned_vector_copy =
        (geom.low_rank == geom.staged_k_padded) &&
        ((geom.low_rank % bf16_per_uint4) == 0U) &&
        mist::is_uint4_aligned(input_rows.elements);

    if (aligned_vector_copy) {
        const std::uint32_t vectors_per_row = geom.staged_k_padded / bf16_per_uint4;
        const std::uint32_t total_vectors = geom.active_rows * vectors_per_row;

        for (std::uint32_t vec_idx = threadIdx.x; vec_idx < total_vectors; vec_idx += stream_mix_threads) {
            const std::uint32_t local_row = vec_idx / vectors_per_row;
            const std::uint32_t col = (vec_idx % vectors_per_row) * bf16_per_uint4;
            const std::uint32_t global_row = geom.first_row + local_row;
            uint4 raw {};

            std::memcpy(
                &raw,
                __builtin_assume_aligned(
                    &input_rows.elements[(static_cast<std::uint64_t>(global_row) * geom.low_rank) + col],
                    sizeof(uint4)),
                sizeof(raw));
            std::memcpy(&staged_inputs[local_row][col], &raw, sizeof(raw));
        }

        return;
    }

    const std::uint32_t total_elements = geom.active_rows * geom.staged_k_padded;

    for (std::uint32_t index = threadIdx.x; index < total_elements; index += stream_mix_threads) {
        const std::uint32_t local_row = index / geom.staged_k_padded;
        const std::uint32_t col = index % geom.staged_k_padded;
        const std::uint32_t global_row = geom.first_row + local_row;

        staged_inputs[local_row][col] = col < geom.low_rank
            ? input_rows.elements[(static_cast<std::uint64_t>(global_row) * geom.low_rank) + col]
            : __float2bfloat16_rn(0.0F);
    }
}

__device__ inline void flush_segment_accumulators(
    const std::uint32_t active_fragments,
    float (&segment_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane],
    float (&logit_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
    for (std::uint32_t frag = 0U; frag < active_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            logit_acc[frag][acc] = __fadd_rn(logit_acc[frag][acc], segment_acc[frag][acc]);
            segment_acc[frag][acc] = 0.0F;
        }
    }
}

struct StreamWeightRows {
    const __nv_bfloat16* lo;
    const __nv_bfloat16* hi;
    std::uint32_t col_lo;
    std::uint32_t col_hi;
};

struct StreamKGroupCoords {
    std::uint32_t k_col;
    std::uint32_t quad;
};

__device__ inline void accumulate_fast_k_group(
    const StreamWeightRows& weights,
    const StreamMixGeometry& geom,
    const __nv_bfloat16 (&staged_inputs)[stream_mix_tile_rows][stream_mix_staged_k_capacity],
    const StreamKGroupCoords coords,
    float (&segment_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
    mist::MmaLaneOperandWords w_lo {};
    mist::MmaLaneOperandWords w_hi {};
    std::memcpy(&w_lo, weights.lo + coords.k_col, sizeof(w_lo));
    std::memcpy(&w_hi, weights.hi + coords.k_col, sizeof(w_hi));

    for (std::uint32_t frag = 0U; frag < geom.active_fragments; ++frag) {
        const std::uint32_t local_row = (frag * mist::mma_activation_rows_per_fragment) + coords.quad;
        const mist::MmaLaneOperandWords in_words = local_row < geom.active_rows
            ? mist::mma_lane_operand_words(&staged_inputs[local_row][coords.k_col])
            : mist::MmaLaneOperandWords {};
        mist::multiply_accumulate_mma_k_group<mist::Bf16MmaShortTileShape>(w_lo, w_hi, in_words, segment_acc[frag]);
    }
}

__device__ inline mist::MmaLaneOperandWords load_general_input_words(
    const StreamMixInputRows input_rows,
    const StreamMixGeometry& geom,
    const __nv_bfloat16 (&staged_inputs)[stream_mix_tile_rows][stream_mix_staged_k_capacity],
    const StreamKGroupCoords coords,
    const std::uint32_t local_row)
{
    if (local_row >= geom.active_rows) {
        return mist::MmaLaneOperandWords {};
    }
    if (coords.k_col + stream_mix_lane_columns <= geom.staged_k_padded) {
        return mist::mma_lane_operand_words(&staged_inputs[local_row][coords.k_col]);
    }
    const std::uint32_t global_row = geom.first_row + local_row;
    if (global_row >= geom.row_count) {
        return mist::MmaLaneOperandWords {};
    }
    return load_bf16_operand_words_safe(
        input_rows.elements + (static_cast<std::uint64_t>(global_row) * geom.low_rank),
        coords.k_col,
        mist::InputColumnCount {geom.low_rank});
}

__device__ inline void accumulate_general_k_group(
    const StreamMixInputRows input_rows,
    const StreamWeightRows& weights,
    const StreamMixGeometry& geom,
    const __nv_bfloat16 (&staged_inputs)[stream_mix_tile_rows][stream_mix_staged_k_capacity],
    const StreamKGroupCoords coords,
    float (&segment_acc)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane])
{
    const mist::InputColumnCount low_rank_arg {geom.low_rank};
    const mist::MmaLaneOperandWords w_lo = weights.col_lo < geom.hidden_size
        ? load_bf16_operand_words_safe(weights.lo, coords.k_col, low_rank_arg)
        : mist::MmaLaneOperandWords {};
    const mist::MmaLaneOperandWords w_hi = weights.col_hi < geom.hidden_size
        ? load_bf16_operand_words_safe(weights.hi, coords.k_col, low_rank_arg)
        : mist::MmaLaneOperandWords {};

    for (std::uint32_t frag = 0U; frag < geom.active_fragments; ++frag) {
        const std::uint32_t local_row = (frag * mist::mma_activation_rows_per_fragment) + coords.quad;
        const mist::MmaLaneOperandWords in_words =
            load_general_input_words(input_rows, geom, staged_inputs, coords, local_row);
        mist::multiply_accumulate_mma_k_group<mist::Bf16MmaShortTileShape>(w_lo, w_hi, in_words, segment_acc[frag]);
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
    const std::uint32_t col_lo = geom.first_column + quad;
    const std::uint32_t col_hi = col_lo + mist::mma_quads_per_warp;
    const std::uint64_t stream_weight_base = static_cast<std::uint64_t>(stream_index) * geom.hidden_size;
    const StreamWeightRows weights {
        weight.elements + ((stream_weight_base + mist::lesser(col_lo, geom.hidden_size - 1U)) * geom.low_rank),
        weight.elements + ((stream_weight_base + mist::lesser(col_hi, geom.hidden_size - 1U)) * geom.low_rank),
        col_lo,
        col_hi,
    };
    const mist::MmaChainSegmentation segments =
        mist::mma_chain_segmentation_of<stream_mix_k_group_columns>(mist::InputColumnCount {geom.low_rank});
    const bool fast_aligned_staged =
        (col_hi < geom.hidden_size) &&
        ((geom.low_rank % stream_mix_k_group_columns) == 0U) &&
        (geom.low_rank <= geom.staged_k_padded);
    float segment_acc[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};
    std::uint32_t next_segment_start = segments.k_groups_per_segment;

    for (std::uint32_t k_group = 0U; k_group < segments.k_group_count; ++k_group) {
        if (k_group == next_segment_start) {
            flush_segment_accumulators(geom.active_fragments, segment_acc, logit_acc);
            next_segment_start += segments.k_groups_per_segment;
        }

        const StreamKGroupCoords coords {
            (k_group * stream_mix_k_group_columns) + (lane_in_quad * stream_mix_lane_columns),
            quad,
        };

        if (fast_aligned_staged) {
            accumulate_fast_k_group(weights, geom, staged_inputs, coords, segment_acc);
        } else {
            accumulate_general_k_group(input_rows, weights, geom, staged_inputs, coords, segment_acc);
        }
    }

    flush_segment_accumulators(geom.active_fragments, segment_acc, logit_acc);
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

    for (std::uint32_t frag = 0U; frag < geom.active_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            const std::uint32_t col = geom.first_column + quad + ((acc / 2U) * mist::mma_quads_per_warp);
            const std::uint32_t row =
                geom.first_row + (frag * mist::mma_activation_rows_per_fragment) + lane_first_row + (acc % 2U);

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

__device__ inline void reduce_and_store_fragments(
    const StreamMixGeometry& geom,
    const float (&warp_mixed)[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane],
    float (&shared_sums)[stream_mix_warps][mist::mma_activation_rows_per_fragment][stream_mix_tile_columns],
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t lane_first_row = (lane % mist::mma_lanes_per_quad) * 2U;
    const auto stream_divisor = static_cast<float>(geom.stream_count);
    const std::uint32_t out_local_row = threadIdx.x / stream_mix_tile_columns;
    const std::uint32_t out_local_col = threadIdx.x % stream_mix_tile_columns;

    for (std::uint32_t frag = 0U; frag < geom.active_fragments; ++frag) {
#pragma unroll
        for (std::uint32_t acc = 0U; acc < mist::mma_fragment_accumulators_per_lane; ++acc) {
            const std::uint32_t local_col = quad + ((acc / 2U) * mist::mma_quads_per_warp);
            const std::uint32_t local_row = lane_first_row + (acc % 2U);
            shared_sums[warp][local_row][local_col] = warp_mixed[frag][acc];
        }
        __syncthreads();

        const std::uint32_t global_row =
            geom.first_row + (frag * mist::mma_activation_rows_per_fragment) + out_local_row;
        const std::uint32_t global_col = geom.first_column + out_local_col;

        if (global_row < geom.row_count && global_col < geom.hidden_size) {
            float total = 0.0F;
#pragma unroll
            for (const auto& warp_slice : shared_sums) {
                total = __fadd_rn(total, warp_slice[out_local_row][out_local_col]);
            }
            output_rows[(static_cast<std::uint64_t>(global_row) * geom.hidden_size) + global_col] =
                __float2bfloat16_rn(__fdiv_rn(total, stream_divisor));
        }
        __syncthreads();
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
    __shared__ float shared_sums[stream_mix_warps][mist::mma_activation_rows_per_fragment][stream_mix_tile_columns];

    const std::uint32_t first_row = blockIdx.x * stream_mix_tile_rows;
    const std::uint32_t first_column = blockIdx.y * stream_mix_tile_columns;

    if (first_row >= row_count.value || first_column >= hidden_size.value) {
        return;
    }

    const std::uint32_t active_rows = mist::lesser(stream_mix_tile_rows, row_count.value - first_row);
    const std::uint32_t active_fragments =
        (active_rows + mist::mma_activation_rows_per_fragment - 1U) / mist::mma_activation_rows_per_fragment;
    const std::uint32_t rounded_k =
        ((low_rank.value + stream_mix_k_group_columns - 1U) / stream_mix_k_group_columns) * stream_mix_k_group_columns;
    const StreamMixGeometry geom {
        first_row,
        active_rows,
        active_fragments,
        first_column,
        stream_count.value,
        hidden_size.value,
        low_rank.value,
        row_count.value,
        mist::lesser(rounded_k, stream_mix_staged_k_capacity),
    };

    stage_low_rank_inputs(input_rows, geom, staged_inputs);
    __syncthreads();

    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    float warp_mixed[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};

    for (std::uint32_t stream_index = warp; stream_index < geom.stream_count; stream_index += stream_mix_warps) {
        float logit_acc[stream_mix_row_fragments][mist::mma_fragment_accumulators_per_lane] {};
        accumulate_stream_logits(input_rows, weight, geom, staged_inputs, stream_index, logit_acc);
        fold_stream_mix(normed_streams, geom, stream_index, logit_acc, warp_mixed);
    }

    reduce_and_store_fragments(geom, warp_mixed, shared_sums, output_rows);
}
