#ifndef MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH
#define MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "nvfp4.cuh"
#include "nvfp4_mma_projection_tile.cuh"
#include "reductions.cuh"

namespace mist {

static_assert(
    projection_tile_rows <= Nvfp4MmaShortTileShape::rows,
    "an expert tile holds at most the rows of one NVFP4 short tile");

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

template <typename LaneInputRowOf>
__device__ inline void project_nvfp4_expert_mma_tile(
    const LaneInputRowOf lane_input_row_of,
    const Nvfp4ExpertWeightArrays weights,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    Nvfp4MmaShortTileShape::Staging& staging,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    if (blockIdx.x >= *tiles.count.elements) {
        return;
    }

    const std::uint32_t expert = tiles.experts.elements[blockIdx.x];
    const std::uint32_t first_column = blockIdx.y * Nvfp4MmaShortTileShape::columns;
    const ProjectionTile tile {
        tiles.first_rows.elements[blockIdx.x],
        tiles.row_counts.elements[blockIdx.x],
        first_column,
        lesser(Nvfp4MmaShortTileShape::columns, output_column_count.value - first_column),
    };
    const std::uint32_t accumulator_scales_per_expert =
        output_column_count.value / weights.output_columns_per_accumulator_scale.value;
    const float accumulator_scale = weights.accumulator_scales.elements
        [(static_cast<std::uint64_t>(expert) * accumulator_scales_per_expert)
         + (first_column / weights.output_columns_per_accumulator_scale.value)];
    const std::uint32_t lane_row =
        tile.first_row + lesser((threadIdx.x % threads_per_warp) / mma_lanes_per_quad, tile.row_count - 1);

    project_nvfp4_short_mma_tile_at<Nvfp4MmaShortTileShape>(
        tile,
        Nvfp4ShortTileOperandRows {
            lane_input_row_of(lane_row),
            nvfp4_weight_rows_from(
                weights.packed_rows,
                weights.block_scale_rows,
                input_column_count,
                (static_cast<std::uint64_t>(expert) * output_column_count.value) + first_column),
        },
        input_column_count,
        output_column_count,
        staging,
        [&](const ProjectionOutputElement element, const float sum) {
            output_rows[element.projection_output_offset] = __float2bfloat16_rn(__fmul_rn(accumulator_scale, sum));
        });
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
