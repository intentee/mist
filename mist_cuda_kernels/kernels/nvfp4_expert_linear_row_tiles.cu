#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "linear_dot_row_tiles.cuh"
#include "nvfp4.cuh"

extern "C" __global__ void __launch_bounds__(mist::projection_tile_threads) nvfp4_expert_linear_row_tiles(
    const __nv_bfloat16* const input_rows,
    const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const mist::BlockScaleRows<const std::uint8_t> block_scale_rows,
    const mist::GlobalScale<const float> global_scales,
    const mist::OutputColumnsPerGlobalScale output_columns_per_global_scale,
    const mist::ExpertTileExperts<const std::uint32_t> tile_experts,
    const mist::ExpertTileFirstRows<const std::uint32_t> tile_first_rows,
    const mist::ExpertTileRowCounts<const std::uint32_t> tile_row_counts,
    const mist::ExpertTileCount<const std::uint32_t> tile_count,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    __shared__ __align__(16) mist::
        ProjectionTileStaging<__nv_bfloat16, mist::Nvfp4WeightRows, mist::projection_tile_chunk_input_columns>
            staging;

    __shared__ mist::Nvfp4BlockMultiplierByScaleCode block_multiplier_by_scale_code;

    if (blockIdx.x >= *tile_count.elements) {
        return;
    }

    const std::uint32_t expert = tile_experts.elements[blockIdx.x];
    const std::uint32_t first_column = blockIdx.y * mist::projection_tile_columns;

    mist::derive_nvfp4_block_multiplier_by_scale_code(
        global_scales.elements
            [(static_cast<std::uint64_t>(expert) * (output_column_count.value / output_columns_per_global_scale.value)) +
             (first_column / output_columns_per_global_scale.value)],
        block_multiplier_by_scale_code);

    const mist::ProjectionTile tile {
        tile_first_rows.elements[blockIdx.x],
        tile_row_counts.elements[blockIdx.x],
        first_column,
        mist::lesser(mist::projection_tile_columns, output_column_count.value - first_column),
    };
    const std::uint64_t expert_weight_rows = static_cast<std::uint64_t>(expert) * output_column_count.value;
    mist::ProjectionLanePartialSums partial_sums;
    mist::ProjectionLaneReducedSums reduced_sums;

    mist::accumulate_projection_tile(
        input_rows,
        mist::Nvfp4WeightRows {
            packed_weight_rows.elements
                + (expert_weight_rows * (input_column_count.value / mist::nvfp4_elements_per_packed_byte)),
            block_scale_rows.elements
                + (expert_weight_rows * (input_column_count.value / mist::nvfp4_elements_per_block)),
            &block_multiplier_by_scale_code,
        },
        input_column_count.value,
        tile,
        staging,
        partial_sums);
    mist::reduce_scatter_projection_sums(partial_sums, reduced_sums);
    mist::store_projection_tile(
        tile,
        output_column_count.value,
        [&](const std::uint64_t projection_output_offset, const std::uint32_t lane_output, const std::uint32_t) {
            output_rows[projection_output_offset] = __float2bfloat16_rn(reduced_sums[lane_output]);
        });
}
