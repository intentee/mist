#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "nvfp4_mma_projection_tile.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Nvfp4MmaRowGridTileShape::Staging);

extern "C" __global__ void __launch_bounds__(mist::Nvfp4MmaRowGridTileShape::threads) nvfp4_linear_mma_row_grid_tiles(
    const mist::PackedInputRows<const std::uint8_t> packed_input_rows,
    const mist::InputBlockScaleRows<const std::uint8_t> input_block_scale_rows,
    const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const mist::BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const mist::AccumulatorScale<const float> accumulator_scales,
    const mist::OutputColumnsPerAccumulatorScale output_columns_per_accumulator_scale,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    extern __shared__ __align__(16) mist::Nvfp4MmaRowGridTileShape::Staging staging[];

    mist::project_nvfp4_row_grid_mma_tile<mist::Nvfp4MmaRowGridTileShape>(
        mist::Nvfp4RowOperands {packed_input_rows.elements, input_block_scale_rows.elements},
        packed_weight_rows,
        weight_block_scale_rows,
        input_column_count,
        output_column_count,
        row_count,
        staging[0],
        mist::ProjectionOutputStore {
            [accumulator_scales, output_columns_per_accumulator_scale](const mist::ProjectionOutputElement element, const float sum) {
                return __fmul_rn(accumulator_scales.elements[element.output_column / output_columns_per_accumulator_scale.value], sum);
            },
            [output_rows](const mist::ProjectionOutputElement element, const float value) {
                output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
            },
        });
}
