#include <cstdint>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"
#include "projection_output_segments.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Bf16MmaLargeRowGridTileShapeStagedByTma::Staging);

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaLargeRowGridTileShapeStagedByTma::threads, mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Bf16MmaLargeRowGridTileShapeStagedByTma::Staging))) split_output_linear_mma_large_row_grid_tiles_staged_by_tma(
    const __grid_constant__ mist::RowGridOperandTensorMaps tensor_maps,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments)
{
    extern __shared__ __align__(mist::swizzled_shared_destination_alignment_bytes) mist::Bf16MmaLargeRowGridTileShapeStagedByTma::Staging staging[];

    mist::project_row_grid_mma_tile_staged_by_tma<mist::Bf16MmaLargeRowGridTileShapeStagedByTma>(
        tensor_maps,
        input_column_count,
        output_column_count,
        row_count,
        mist::projection_tile_index_of_thread_block(),
        staging[0],
        mist::ProjectionOutputStore {
            mist::SumAsOutputValue {},
            [output_segments](const mist::ProjectionOutputElement element, const float value) {
                mist::store_into_output_segment(output_segments, element, value);
            },
        });
}
