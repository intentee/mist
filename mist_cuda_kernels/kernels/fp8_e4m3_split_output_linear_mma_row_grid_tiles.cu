#include <cstdint>

#include <cuda_fp8.h>

#include "fp8_e4m3_mma_projection.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "projection_output_segments.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Fp8E4m3MmaRowGridTileShape::Staging);

extern "C" __global__ void __launch_bounds__(mist::Fp8E4m3MmaRowGridTileShape::threads) fp8_e4m3_split_output_linear_mma_row_grid_tiles(
    const __nv_fp8_e4m3* const input_code_rows,
    const mist::TokenScales<const float> token_scales,
    const mist::WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments)
{
    extern __shared__ __align__(16) mist::Fp8E4m3MmaRowGridTileShape::Staging staging[];

    mist::project_fp8_e4m3_rows_on_tensor_cores<mist::Fp8E4m3MmaRowGridTileShape>(
        input_code_rows,
        token_scales,
        weight_code_rows,
        output_channel_scales,
        input_column_count,
        output_column_count,
        row_count,
        staging[0],
        [output_segments, output_column_count](const mist::ProjectionOutputElement element, const float scaled_sum) {
            mist::store_into_output_segment(output_segments, output_column_count, element, scaled_sum);
        });
}
