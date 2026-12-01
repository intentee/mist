#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "fp8_e4m3_mma_projection.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"

extern "C" __global__ void __launch_bounds__(mist::Fp8E4m3MmaShortTileShape::threads) fp8_e4m3_linear_mma_short_tiles(
    const __nv_fp8_e4m3* const input_code_rows,
    const mist::TokenScales<const float> token_scales,
    const mist::WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    __shared__ __align__(16) mist::Fp8E4m3MmaShortTileShape::Staging staging;

    mist::project_fp8_e4m3_rows_on_tensor_cores<mist::Fp8E4m3MmaShortTileShape>(
        input_code_rows,
        token_scales,
        weight_code_rows,
        output_channel_scales,
        input_column_count,
        output_column_count,
        row_count,
        staging,
        [output_rows](const mist::ProjectionOutputElement element, const float scaled_sum) {
            output_rows[element.projection_output_offset] = __float2bfloat16_rn(scaled_sum);
        });
}
