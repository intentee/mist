#include <cstdint>

#include <cuda_bf16.h>

#include "fp8_e4m3_mma_projection.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Fp8E4m3MmaRowGridTileShapeStagedByTma::Staging);

extern "C" __global__ void __launch_bounds__(mist::Fp8E4m3MmaRowGridTileShapeStagedByTma::threads, mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Fp8E4m3MmaRowGridTileShapeStagedByTma::Staging))) fp8_e4m3_linear_mma_row_grid_tiles_staged_by_tma(
    const __grid_constant__ mist::RowGridOperandTensorMaps tensor_maps,
    const mist::TokenScales<const float> token_scales,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    extern __shared__ __align__(mist::swizzled_shared_destination_alignment_bytes) mist::Fp8E4m3MmaRowGridTileShapeStagedByTma::Staging staging[];

    mist::project_fp8_e4m3_rows_staged_by_tma_at<mist::Fp8E4m3MmaRowGridTileShapeStagedByTma>(
        tensor_maps,
        token_scales,
        output_channel_scales,
        input_column_count,
        output_column_count,
        row_count,
        mist::projection_tile_index_of_thread_block(),
        staging[0],
        [output_rows](const mist::ProjectionOutputElement element, const float scaled_sum) {
            output_rows[element.projection_output_offset] = __float2bfloat16_rn(scaled_sum);
        });
}
