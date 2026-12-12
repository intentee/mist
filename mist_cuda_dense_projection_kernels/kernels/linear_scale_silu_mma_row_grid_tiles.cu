#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "linear_scale_silu_epilogue.cuh"
#include "mma_projection_tile.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Bf16MmaRowGridTileShape::Staging);

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaRowGridTileShape::threads, mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Bf16MmaRowGridTileShape::Staging))) linear_scale_silu_mma_row_grid_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ScaleSiluFactor pre_silu_scale,
    __nv_bfloat16* const output_rows)
{
    extern __shared__ __align__(16) mist::Bf16MmaRowGridTileShape::Staging staging[];

    mist::project_mma_tile<mist::Bf16MmaRowGridTileShape>(
        input_rows,
        mist::WeightRows<const __nv_bfloat16> {weight},
        input_column_count,
        output_column_count,
        row_count,
        staging[0],
        mist::ProjectionOutputStore {
            [pre_silu_scale](const mist::ProjectionOutputElement /*element*/, const float sum) {
                return mist::apply_bf16_scale_silu(sum, pre_silu_scale.value);
            },
            [output_rows](const mist::ProjectionOutputElement element, const float value) {
                output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
            },
        });
}
