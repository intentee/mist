#ifndef MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH
#define MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mixture_of_experts.cuh"
#include "mma_projection_tile.cuh"
#include "nvfp4.cuh"
#include "nvfp4_mma_projection_tile.cuh"
#include "reductions.cuh"

namespace mist {

struct ExpertTiles {
    ExpertTileExperts<const std::uint32_t> experts;
    ExpertTileFirstRows<const std::uint32_t> first_rows;
    ExpertTileRowCounts<const std::uint32_t> row_counts;
    ExpertTileCount<const std::uint32_t> count;
};

struct Nvfp4ExpertWeightArrays {
    PackedWeightRows<const std::uint8_t> packed_rows;
    BlockScaleRows<const std::uint8_t> block_scale_rows;
    AccumulatorScale<const float> accumulator_scales;
    OutputColumnsPerAccumulatorScale output_columns_per_accumulator_scale;
};

constexpr std::uint32_t nvfp4_expert_tile_warps_per_block = MIST_NVFP4_EXPERT_TILE_WARPS_PER_BLOCK;
constexpr std::uint32_t nvfp4_expert_tile_threads_per_block = nvfp4_expert_tile_warps_per_block * threads_per_warp;

using Nvfp4ExpertTileShape =
    Nvfp4MmaTallTileShapeOf<nvfp4_expert_tile_row_fragments, MIST_NVFP4_EXPERT_TILE_K_GROUPS_PER_REGISTER_BATCH>;

template <typename LaneInputRowOf>
__device__ inline Nvfp4TallTileLaneLayout<nvfp4_expert_tile_row_fragments> nvfp4_expert_tile_lane_layout(
    const LaneInputRowOf lane_input_row_of,
    const Nvfp4RowOperands expert_weight_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile)
{
    Nvfp4TallTileLaneLayout<nvfp4_expert_tile_row_fragments> lane_layout {
        nvfp4_weight_lane_rows(
            PackedWeightRows<const std::uint8_t> {expert_weight_rows.packed_codes},
            BlockScaleRows<const std::uint8_t> {expert_weight_rows.block_scales},
            input_column_count,
            tile),
        {},
        (tile.row_count + mma_activation_rows_per_fragment - 1) / mma_activation_rows_per_fragment,
    };

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < nvfp4_expert_tile_row_fragments; ++row_fragment) {
        lane_layout.inputs_of_row_fragments[row_fragment] = lane_input_row_of(
            tile.first_row
            + lesser(
                (row_fragment * mma_activation_rows_per_fragment) + ((threadIdx.x % threads_per_warp) / mma_lanes_per_quad),
                tile.row_count - 1));
    }

    return lane_layout;
}

__device__ inline void multiply_accumulate_nvfp4_k_group_of_in_bounds_row_fragments(
    const Nvfp4ExpertTileShape::KGroupOperands& operands,
    const std::uint32_t in_bounds_row_fragment_count,
    Nvfp4ExpertTileShape::Accumulators& segment_accumulators)
{
#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < nvfp4_expert_tile_row_fragments; ++row_fragment) {
        if (row_fragment < in_bounds_row_fragment_count) {
            multiply_accumulate_nvfp4_k_group(
                operands.weights, operands.inputs_of_row_fragments[row_fragment], segment_accumulators[row_fragment]);
        }
    }
}

struct Nvfp4ExpertTileOutput {
    ProjectionTile tile;
    OutputColumnCount output_column_count;
    float accumulator_scale;
    __nv_bfloat16* output_rows;
};

__device__ inline void store_in_bounds_row_fragments(
    const Nvfp4ExpertTileOutput output,
    const std::uint32_t in_bounds_row_fragment_count,
    const Nvfp4ExpertTileShape::Accumulators& running_sum_of_segments)
{
#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < nvfp4_expert_tile_row_fragments; ++row_fragment) {
        if (row_fragment < in_bounds_row_fragment_count) {
            store_mma_fragment(
                output.tile,
                output.output_column_count,
                row_fragment,
                running_sum_of_segments[row_fragment],
                [&](const ProjectionOutputElement element, const float sum) {
                    output.output_rows[element.projection_output_offset] =
                        __float2bfloat16_rn(__fmul_rn(output.accumulator_scale, sum));
                });
        }
    }
}

template <typename LaneInputRowOf>
__device__ inline void project_nvfp4_expert_mma_tile(
    const LaneInputRowOf lane_input_row_of,
    const Nvfp4ExpertWeightArrays weights,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows)
{
    using KGroupOperands = Nvfp4ExpertTileShape::KGroupOperands;

    cudaGridDependencySynchronize();

    const std::uint32_t first_column =
        ((blockIdx.y * nvfp4_expert_tile_warps_per_block) + (threadIdx.x / threads_per_warp)) * mma_output_columns_per_warp;

    if (blockIdx.x >= *tiles.count.elements || first_column >= output_column_count.value) {
        return;
    }

    const std::uint32_t expert = tiles.experts.elements[blockIdx.x];
    const ProjectionTile tile {
        tiles.first_rows.elements[blockIdx.x],
        tiles.row_counts.elements[blockIdx.x],
        first_column,
        lesser(mma_output_columns_per_warp, output_column_count.value - first_column),
    };
    const std::uint32_t accumulator_scales_per_expert =
        output_column_count.value / weights.output_columns_per_accumulator_scale.value;
    const float accumulator_scale = weights.accumulator_scales.elements
        [(static_cast<std::uint64_t>(expert) * accumulator_scales_per_expert)
         + (first_column / weights.output_columns_per_accumulator_scale.value)];
    const Nvfp4TallTileLaneLayout<nvfp4_expert_tile_row_fragments> lane_layout = nvfp4_expert_tile_lane_layout(
        lane_input_row_of,
        nvfp4_weight_rows_from(
            weights.packed_rows,
            weights.block_scale_rows,
            input_column_count,
            static_cast<std::uint64_t>(expert) * output_column_count.value),
        input_column_count,
        tile);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<nvfp4_k_group_input_columns>(input_column_count);
    Nvfp4ExpertTileShape::Accumulators segment_accumulators {};
    Nvfp4ExpertTileShape::Accumulators running_sum_of_segments {};
    KGroupOperands next_operands[Nvfp4ExpertTileShape::k_groups_per_register_batch];

#pragma unroll
    for (std::uint32_t batch_k_group = 0; batch_k_group < Nvfp4ExpertTileShape::k_groups_per_register_batch;
         ++batch_k_group) {
        if (batch_k_group < segments.k_group_count) {
            load_nvfp4_k_group_operands<Nvfp4ExpertTileShape>(lane_layout, batch_k_group, next_operands[batch_k_group]);
        }
    }

    for (std::uint32_t batch_first_k_group = 0; batch_first_k_group < segments.k_group_count;
         batch_first_k_group += Nvfp4ExpertTileShape::k_groups_per_register_batch) {
        KGroupOperands operands[Nvfp4ExpertTileShape::k_groups_per_register_batch];
        const std::uint32_t next_batch_first_k_group =
            batch_first_k_group + Nvfp4ExpertTileShape::k_groups_per_register_batch;

#pragma unroll
        for (std::uint32_t batch_k_group = 0; batch_k_group < Nvfp4ExpertTileShape::k_groups_per_register_batch;
             ++batch_k_group) {
            operands[batch_k_group] = next_operands[batch_k_group];

            if (next_batch_first_k_group + batch_k_group < segments.k_group_count) {
                load_nvfp4_k_group_operands<Nvfp4ExpertTileShape>(
                    lane_layout, next_batch_first_k_group + batch_k_group, next_operands[batch_k_group]);
            }
        }

#pragma unroll
        for (std::uint32_t batch_k_group = 0; batch_k_group < Nvfp4ExpertTileShape::k_groups_per_register_batch;
             ++batch_k_group) {
            const std::uint32_t k_group = batch_first_k_group + batch_k_group;

            if (k_group < segments.k_group_count) {
                if (k_group != 0 && k_group % segments.k_groups_per_segment == 0) {
                    move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
                }

                multiply_accumulate_nvfp4_k_group_of_in_bounds_row_fragments(
                    operands[batch_k_group], lane_layout.in_bounds_row_fragment_count, segment_accumulators);
            }
        }
    }

    move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
    store_in_bounds_row_fragments(
        Nvfp4ExpertTileOutput {tile, output_column_count, accumulator_scale, output_rows},
        lane_layout.in_bounds_row_fragment_count,
        running_sum_of_segments);
}

__device__ inline Nvfp4RowOperands nvfp4_input_row_at(
    const Nvfp4RowOperands input_rows,
    const InputColumnCount input_column_count,
    const std::uint64_t row)
{
    return Nvfp4RowOperands {
        input_rows.packed_codes + (row * (input_column_count.value / nvfp4_elements_per_packed_byte)),
        input_rows.block_scales + (row * (input_column_count.value / nvfp4_elements_per_block)),
    };
}

}

#endif
