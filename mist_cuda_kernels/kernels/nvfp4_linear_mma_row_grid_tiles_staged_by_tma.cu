#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"
#include "nvfp4_mma_projection_tile.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Nvfp4MmaRowGridTileShapeStagedByTma::Staging);

extern "C" __global__ void __launch_bounds__(mist::Nvfp4MmaRowGridTileShapeStagedByTma::threads, mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Nvfp4MmaRowGridTileShapeStagedByTma::Staging))) nvfp4_linear_mma_row_grid_tiles_staged_by_tma(
    const __grid_constant__ mist::Nvfp4InputTensorMaps input_maps,
    const __grid_constant__ mist::Nvfp4WeightTensorMaps weight_maps,
    const mist::AccumulatorScale<const float> accumulator_scales,
    const mist::OutputColumnsPerAccumulatorScale output_columns_per_accumulator_scale,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    extern __shared__ __align__(mist::swizzled_shared_destination_alignment_bytes) mist::Nvfp4MmaRowGridTileShapeStagedByTma::Staging staging[];

    mist::project_nvfp4_mma_row_grid_tile_staged_by_tma<mist::Nvfp4MmaRowGridTileShapeStagedByTma>(
        input_maps,
        weight_maps,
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
