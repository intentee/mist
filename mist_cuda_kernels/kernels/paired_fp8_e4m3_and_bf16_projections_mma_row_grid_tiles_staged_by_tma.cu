#include <cstdint>

#include <cuda_bf16.h>

#include "paired_fp8_e4m3_and_bf16_projections_tiles.cuh"
#include "kernel_arguments.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"
#include "projection_output_segments.cuh"

namespace {

using TileShapes = mist::PairedTileShapes<mist::Fp8E4m3MmaRowGridTileShapeStagedByTma, mist::Bf16MmaLargeRowGridTileShapeStagedByTma>;

}

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = TileShapes::largest_staging_bytes;

extern "C" __global__ void __launch_bounds__(TileShapes::threads, mist::multiprocessor_blocks_by_shared_memory(TileShapes::largest_staging_bytes)) paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma(
    const __grid_constant__ mist::RowGridOperandTensorMaps fp8_e4m3_tensor_maps,
    const mist::TokenScales<const float> token_scales,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments,
    const mist::PairedBf16OutputColumnCount bf16_output_column_count,
    const __grid_constant__ mist::RowGridOperandTensorMaps bf16_tensor_maps,
    const mist::PairedBf16OutputRows<__nv_bfloat16> bf16_output_rows)
{
    extern __shared__ __align__(mist::swizzled_shared_destination_alignment_bytes) mist::Fp8E4m3MmaRowGridTileShapeStagedByTma::Staging fp8_e4m3_staging[];
    extern __shared__ __align__(mist::swizzled_shared_destination_alignment_bytes) mist::Bf16MmaLargeRowGridTileShapeStagedByTma::Staging bf16_staging[];

    mist::project_tile_of_either_paired_projection_staged_by_tma<mist::Fp8E4m3MmaRowGridTileShapeStagedByTma, mist::Bf16MmaLargeRowGridTileShapeStagedByTma>(
        mist::Fp8E4m3ProjectionTensorMapOperands {&fp8_e4m3_tensor_maps, token_scales, output_channel_scales, output_column_count, output_segments},
        mist::Bf16ProjectionTensorMapOperands {&bf16_tensor_maps, bf16_output_column_count, bf16_output_rows},
        mist::PairedProjectionShape {input_column_count, row_count},
        fp8_e4m3_staging[0],
        bf16_staging[0]);
}
