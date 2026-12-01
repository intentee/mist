#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "paired_fp8_e4m3_and_bf16_projections_tiles.cuh"
#include "kernel_arguments.cuh"
#include "mma_projection_tile.cuh"
#include "projection_output_segments.cuh"

namespace {

using TileShapes = mist::PairedTileShapes<mist::Fp8E4m3MmaRowGridTileShape, mist::Bf16MmaLargeRowGridTileShape>;

}

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = TileShapes::largest_staging_bytes;

extern "C" __global__ void __launch_bounds__(TileShapes::threads) paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles(
    const __nv_fp8_e4m3* const input_code_rows,
    const mist::TokenScales<const float> token_scales,
    const mist::WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments,
    const mist::PairedBf16InputRows<const __nv_bfloat16> bf16_input_rows,
    const mist::PairedBf16Weight<const __nv_bfloat16> bf16_weight,
    const mist::PairedBf16OutputColumnCount bf16_output_column_count,
    const mist::PairedBf16OutputRows<__nv_bfloat16> bf16_output_rows)
{
    extern __shared__ __align__(16) mist::Fp8E4m3MmaRowGridTileShape::Staging fp8_e4m3_staging[];
    extern __shared__ __align__(16) mist::Bf16MmaLargeRowGridTileShape::Staging bf16_staging[];

    mist::project_tile_of_either_paired_projection<mist::Fp8E4m3MmaRowGridTileShape, mist::Bf16MmaLargeRowGridTileShape>(
        mist::Fp8E4m3SplitOutputProjectionOperands {
            input_code_rows, token_scales, weight_code_rows, output_channel_scales, output_column_count, output_segments},
        mist::Bf16ProjectionOperands {bf16_input_rows, bf16_weight, bf16_output_column_count, bf16_output_rows},
        mist::PairedProjectionShape {input_column_count, row_count},
        fp8_e4m3_staging[0],
        bf16_staging[0]);
}
