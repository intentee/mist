#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "nvfp4_expert_mma_projection_tile.cuh"
#include "nvfp4_mma_projection_tile.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Nvfp4ExpertTileShape::Staging);

extern "C" __global__ void __launch_bounds__(mist::Nvfp4ExpertTileShape::threads)
    nvfp4_expert_linear_mma_tiles_gathering_token_rows(
        const mist::PackedInputRows<const std::uint8_t> packed_token_rows,
        const mist::InputBlockScaleRows<const std::uint8_t> token_block_scale_rows,
        const mist::GroupedRowTokenIndices<const std::uint32_t> grouped_row_token_indices,
        const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
        const mist::BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
        const mist::AccumulatorScale<const float> accumulator_scales,
        const mist::OutputColumnsPerAccumulatorScale output_columns_per_accumulator_scale,
        const mist::ExpertTileExperts<const std::uint32_t> tile_experts,
        const mist::ExpertTileFirstRows<const std::uint32_t> tile_first_rows,
        const mist::ExpertTileRowCounts<const std::uint32_t> tile_row_counts,
        const mist::ExpertTileCount<const std::uint32_t> tile_count,
        const mist::InputColumnCount input_column_count,
        const mist::OutputColumnCount output_column_count,
        __nv_bfloat16* const output_rows)
{
    extern __shared__ __align__(16) mist::Nvfp4ExpertTileShape::Staging staging[];

    const mist::Nvfp4RowOperands token_rows {packed_token_rows.elements, token_block_scale_rows.elements};

    mist::project_nvfp4_expert_mma_tile(
        [&](const std::uint32_t grouped_row) {
            return mist::nvfp4_input_row_at(
                token_rows, input_column_count, grouped_row_token_indices.elements[grouped_row]);
        },
        mist::Nvfp4ExpertWeightArrays {
            packed_weight_rows,
            weight_block_scale_rows,
            accumulator_scales,
            output_columns_per_accumulator_scale,
        },
        mist::ExpertTiles {tile_experts, tile_first_rows, tile_row_counts, tile_count},
        input_column_count,
        output_column_count,
        output_rows,
        staging[0]);
}
