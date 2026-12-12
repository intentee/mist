#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "router_and_split_output_store.cuh"

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaShortTileShape::threads) router_and_split_output_linear_mma_short_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::RouterAndSplitOutputDestination destination)
{
    __shared__ __align__(16) mist::Bf16MmaShortTileShape::Staging staging;

    mist::project_mma_tile<mist::Bf16MmaShortTileShape>(
        input_rows,
        mist::WeightRows<const __nv_bfloat16> {weight},
        input_column_count,
        output_column_count,
        row_count,
        staging,
        mist::ProjectionOutputStore {
            mist::SumAsOutputValue {},
            [destination](const mist::ProjectionOutputElement element, const float value) {
                mist::store_router_or_split_output(destination, element, value);
            },
        });
}
