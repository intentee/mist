#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaRegisterDirectShortTileShape::threads) logit_mma_short_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    float* const output_rows)
{
    __shared__ __align__(16) mist::Bf16MmaRegisterDirectShortTileShape::Staging staging;

    mist::project_register_direct_short_mma_tile<mist::Bf16MmaRegisterDirectShortTileShape>(
        input_rows,
        mist::WeightRows<const __nv_bfloat16> {weight},
        input_column_count,
        output_column_count,
        row_count,
        mist::projection_tile_index_of_thread_block(),
        staging,
        mist::ProjectionOutputStore {
            mist::SumAsOutputValue {},
            [output_rows](const mist::ProjectionOutputElement element, const float value) {
                output_rows[element.projection_output_offset] = value;
            },
        });
}
