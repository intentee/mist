#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "linear_scale_silu_epilogue.cuh"
#include "mma_projection_tile.cuh"

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaTallTileShape::threads) linear_scale_silu_mma_tall_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ScaleSiluFactor pre_silu_scale,
    __nv_bfloat16* const output_rows)
{
    __shared__ __align__(16) mist::Bf16MmaTallTileShape::Staging staging;

    mist::project_mma_tile<mist::Bf16MmaTallTileShape>(
        input_rows,
        mist::WeightRows<const __nv_bfloat16> {weight},
        input_column_count,
        output_column_count,
        row_count,
        staging,
        mist::ProjectionOutputStore {
            [pre_silu_scale](const mist::ProjectionOutputElement /*element*/, const float sum) {
                return mist::apply_bf16_scale_silu(sum, pre_silu_scale.value);
            },
            [output_rows](const mist::ProjectionOutputElement element, const float value) {
                output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
            },
        });
}
