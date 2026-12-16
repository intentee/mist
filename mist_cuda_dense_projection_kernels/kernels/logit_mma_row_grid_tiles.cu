#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Bf16MmaRowGridTileShape::Staging);

extern "C" __global__ void __launch_bounds__(mist::Bf16MmaRowGridTileShape::threads, mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Bf16MmaRowGridTileShape::Staging))) logit_mma_row_grid_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::OutputColumnOffset output_column_offset,
    const mist::OutputRowStride output_row_stride,
    float* const output_rows)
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
            mist::SumAsOutputValue {},
            [output_rows, output_column_offset, output_row_stride](
                const mist::ProjectionOutputElement element, const float value) {
                const std::uint64_t offset =
                    (static_cast<std::uint64_t>(element.row) * output_row_stride.value) +
                    output_column_offset.value + element.output_column;
                output_rows[offset] = value;
            },
        });
}
