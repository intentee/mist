#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t split_k_prefetch_k_groups = 2U;
constexpr std::uint32_t split_k_group_columns = mist::mma_k_group_row_bytes / sizeof(__nv_bfloat16);
constexpr std::uint32_t split_k_lane_columns = split_k_group_columns / mist::mma_lanes_per_quad;

struct SplitKCount {
    std::uint32_t value;
};

struct SplitKWeightRows {
    const __nv_bfloat16* col;
    const __nv_bfloat16* col_plus_8;
};

struct SplitKWeightPair {
    mist::MmaLaneOperandWords col;
    mist::MmaLaneOperandWords col_plus_8;
};

struct SplitKBatchRange {
    std::uint32_t batch_first;
    std::uint32_t end_k_group;
    std::uint32_t lane_in_quad_offset;
    mist::InputColumnCount input_column_count;
};

__device__ inline void load_split_k_weight_batch(
    const SplitKWeightRows weight_rows,
    const SplitKBatchRange range,
    SplitKWeightPair (&batch)[split_k_prefetch_k_groups])
{
#pragma unroll
    for (std::uint32_t step = 0U; step < split_k_prefetch_k_groups; ++step) {
        const std::uint32_t k_group = range.batch_first + step;
        if (k_group < range.end_k_group) {
            const std::uint32_t column = (k_group * split_k_group_columns) + range.lane_in_quad_offset;
            batch[step] = SplitKWeightPair {
                mist::loaded_mma_lane_operand_words(weight_rows.col, column, range.input_column_count),
                mist::loaded_mma_lane_operand_words(weight_rows.col_plus_8, column, range.input_column_count),
            };
        }
    }
}

__device__ inline void accumulate_split_k_weight_batch(
    const SplitKWeightPair (&batch)[split_k_prefetch_k_groups],
    const __nv_bfloat16* const (&input_rows_of_fragments)[mist::Bf16MmaTallTileShape::row_fragments],
    const std::uint32_t in_bounds_row_fragment_count,
    const SplitKBatchRange range,
    mist::Bf16MmaTallTileShape::Accumulators& accumulators)
{
#pragma unroll
    for (std::uint32_t step = 0U; step < split_k_prefetch_k_groups; ++step) {
        const std::uint32_t k_group = range.batch_first + step;
        if (k_group < range.end_k_group) {
            const std::uint32_t column = (k_group * split_k_group_columns) + range.lane_in_quad_offset;
#pragma unroll
            for (std::uint32_t row_fragment = 0U; row_fragment < mist::Bf16MmaTallTileShape::row_fragments;
                 ++row_fragment) {
                if (row_fragment < in_bounds_row_fragment_count) {
                    mist::multiply_accumulate_mma_k_group<mist::Bf16MmaTallTileShape>(
                        batch[step].col,
                        batch[step].col_plus_8,
                        mist::loaded_mma_lane_operand_words(
                            input_rows_of_fragments[row_fragment], column, range.input_column_count),
                        accumulators[row_fragment]);
                }
            }
        }
    }
}

}

extern "C" __global__ void __launch_bounds__(mist::threads_per_warp) linear_scale_silu_mma_split_k_tiles(
    const __nv_bfloat16* const input_rows,
    const mist::WeightRows<const __nv_bfloat16> weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const SplitKCount split_k,
    float* const partial_sums)
{
    using Shape = mist::Bf16MmaTallTileShape;

    const std::uint32_t row_tile = blockIdx.x / split_k.value;
    const std::uint32_t segment = blockIdx.x % split_k.value;
    const mist::ProjectionTile tile = mist::mma_projection_tile_at<Shape>(
        mist::ProjectionTileIndex {row_tile, blockIdx.y}, row_count.value, output_column_count.value);
    const mist::MmaChainSegmentation segments =
        mist::mma_chain_segmentation_of<split_k_group_columns>(input_column_count);
    const std::uint32_t first_k_group = mist::lesser(segment * segments.k_groups_per_segment, segments.k_group_count);
    const std::uint32_t end_k_group =
        mist::lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const std::uint32_t in_bounds_row_fragment_count =
        (tile.row_count + mist::mma_activation_rows_per_fragment - 1U) / mist::mma_activation_rows_per_fragment;

    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t lane_in_quad_offset = (lane % mist::mma_lanes_per_quad) * split_k_lane_columns;
    const SplitKWeightRows weight_rows {
        weight.elements + (static_cast<std::uint64_t>(tile.first_column + mist::lesser(quad, tile.column_count - 1U)) *
                           input_column_count.value),
        weight.elements +
            (static_cast<std::uint64_t>(
                 tile.first_column + mist::lesser(quad + mist::mma_quads_per_warp, tile.column_count - 1U)) *
             input_column_count.value),
    };
    const __nv_bfloat16* input_rows_of_fragments[Shape::row_fragments];

#pragma unroll
    for (std::uint32_t row_fragment = 0U; row_fragment < Shape::row_fragments; ++row_fragment) {
        const std::uint32_t tile_row =
            mist::lesser((row_fragment * mist::mma_activation_rows_per_fragment) + quad, tile.row_count - 1U);
        input_rows_of_fragments[row_fragment] =
            input_rows + (static_cast<std::uint64_t>(tile.first_row + tile_row) * input_column_count.value);
    }

    typename Shape::Accumulators accumulators;
    mist::set_to_zero(accumulators);

    SplitKWeightPair next_weights[split_k_prefetch_k_groups] {};
    load_split_k_weight_batch(
        weight_rows, SplitKBatchRange {first_k_group, end_k_group, lane_in_quad_offset, input_column_count}, next_weights);

    cudaGridDependencySynchronize();

    for (std::uint32_t batch_first = first_k_group; batch_first < end_k_group;
         batch_first += split_k_prefetch_k_groups) {
        SplitKWeightPair weights[split_k_prefetch_k_groups];
#pragma unroll
        for (std::uint32_t step = 0U; step < split_k_prefetch_k_groups; ++step) {
            weights[step] = next_weights[step];
        }

        const std::uint32_t next_batch_first = batch_first + split_k_prefetch_k_groups;
        if (next_batch_first < end_k_group) {
            load_split_k_weight_batch(
                weight_rows,
                SplitKBatchRange {next_batch_first, end_k_group, lane_in_quad_offset, input_column_count},
                next_weights);
        }

        accumulate_split_k_weight_batch(
            weights,
            input_rows_of_fragments,
            in_bounds_row_fragment_count,
            SplitKBatchRange {batch_first, end_k_group, lane_in_quad_offset, input_column_count},
            accumulators);
    }

    const std::uint64_t split_stride =
        static_cast<std::uint64_t>(row_count.value) * static_cast<std::uint64_t>(output_column_count.value);
    float* const split_partials = partial_sums + (static_cast<std::uint64_t>(segment) * split_stride);

    for (std::uint32_t row_fragment = 0U; row_fragment < in_bounds_row_fragment_count; ++row_fragment) {
        mist::store_mma_fragment(
            tile,
            output_column_count,
            row_fragment,
            accumulators[row_fragment],
            mist::ProjectionOutputStore {
                mist::SumAsOutputValue {},
                [split_partials](const mist::ProjectionOutputElement element, const float value) {
                    split_partials[element.projection_output_offset] = value;
                },
            });
    }
}
