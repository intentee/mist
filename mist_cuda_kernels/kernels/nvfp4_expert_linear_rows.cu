#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "nvfp4.cuh"

extern "C" __global__ void nvfp4_expert_linear_rows(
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

    const std::uint32_t output_column = mist::warp_output_column();

    if (blockIdx.x >= *tile_count.elements || output_column >= output_column_count.value) {
        return;
    }

    const std::uint32_t expert = tile_experts.elements[blockIdx.x];
    const std::uint32_t tile_first_row = tile_first_rows.elements[blockIdx.x];
    const mist::RowCount tile_row_count {tile_row_counts.elements[blockIdx.x]};
    const std::uint64_t expert_weight_row =
        (static_cast<std::uint64_t>(expert) * output_column_count.value) + output_column;
    const mist::Nvfp4WeightRow weight_row {
        packed_weight_rows.elements + (expert_weight_row * (input_column_count.value / mist::nvfp4_elements_per_packed_byte)),
        block_scale_rows.elements + (expert_weight_row * (input_column_count.value / mist::nvfp4_elements_per_block)),
        global_scales.elements
            [(static_cast<std::uint64_t>(expert) * (output_column_count.value / output_columns_per_global_scale.value)) +
             (output_column / output_columns_per_global_scale.value)],
    };
    const __nv_bfloat16* const tile_input_rows =
        input_rows + (static_cast<std::uint64_t>(tile_first_row) * input_column_count.value);

    for (std::uint32_t first_tile_row = 0; first_tile_row < tile_row_count.value;
         first_tile_row += mist::projection_rows_kernel_rows_per_group) {
        mist::project_row_group(
            mist::projection_row_group(tile_input_rows, first_tile_row, tile_row_count, input_column_count),
            weight_row,
            [&](const std::uint32_t group_row, const float sum) {
                output_rows[(static_cast<std::uint64_t>(tile_first_row + first_tile_row + group_row) * output_column_count.value)
                            + output_column] = __float2bfloat16_rn(sum);
            });
    }
}
