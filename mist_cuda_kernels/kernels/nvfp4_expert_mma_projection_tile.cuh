#ifndef MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH
#define MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "lesser.cuh"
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

constexpr std::uint32_t nvfp4_expert_tile_mma_warps = MIST_NVFP4_EXPERT_TILE_MMA_WARPS;

using Nvfp4ExpertTileShape = Nvfp4MmaRowGridTileShapeOf<
    nvfp4_expert_tile_row_fragments,
    1,
    1,
    nvfp4_expert_tile_mma_warps,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_NVFP4_EXPERT_TILE_CHUNK_BUFFERS,
    row_grid_tile_staging_threads>;

template <typename InputRowOf>
__device__ inline void project_nvfp4_expert_mma_tile(
    const InputRowOf input_row_operands_of,
    const Nvfp4ExpertWeightArrays weights,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows,
    Nvfp4ExpertTileShape::Staging& staging)
{
    cudaGridDependencySynchronize();

    const std::uint32_t first_column = blockIdx.y * Nvfp4ExpertTileShape::columns;

    if (blockIdx.x >= *tiles.count.elements || first_column >= output_column_count.value) {
        return;
    }

    const std::uint32_t expert = tiles.experts.elements[blockIdx.x];
    const ProjectionTile tile {
        tiles.first_rows.elements[blockIdx.x],
        tiles.row_counts.elements[blockIdx.x],
        first_column,
        lesser(Nvfp4ExpertTileShape::columns, output_column_count.value - first_column),
    };
    const float* const expert_accumulator_scales = weights.accumulator_scales.elements
        + (static_cast<std::uint64_t>(expert) * (output_column_count.value / weights.output_columns_per_accumulator_scale.value));

    project_nvfp4_row_grid_tile_of_gathered_input_rows<Nvfp4ExpertTileShape>(
        tile,
        [&](const std::uint32_t tile_row) { return input_row_operands_of(tile.first_row + tile_row); },
        nvfp4_weight_rows_from(
            weights.packed_rows,
            weights.block_scale_rows,
            input_column_count,
            (static_cast<std::uint64_t>(expert) * output_column_count.value) + first_column),
        input_column_count,
        output_column_count,
        staging,
        ProjectionOutputStore {
            [expert_accumulator_scales, &weights](const ProjectionOutputElement element, const float sum) {
                return __fmul_rn(expert_accumulator_scales[element.output_column / weights.output_columns_per_accumulator_scale.value], sum);
            },
            [output_rows](const ProjectionOutputElement element, const float value) {
                output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
            },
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
