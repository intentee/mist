#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "linear_dot_row_tiles.cuh"

extern "C" __global__ void __launch_bounds__(mist::projection_tile_threads) f32_affine_row_tiles(
    const float* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const bias,
    const std::uint32_t input_column_count,
    const std::uint32_t output_column_count,
    const std::uint32_t row_count,
    float* const output_rows)
{
    __shared__ __align__(16) mist::ProjectionTileStaging<float, __nv_bfloat16> staging;
    const mist::ProjectionTile tile = mist::projection_tile(row_count, output_column_count);
    float sums[mist::projection_tile_rows][mist::projection_tile_columns_per_warp];

    mist::accumulate_projection_tile(
        input_rows, weight, input_column_count, tile, staging, sums);
    mist::store_projection_tile(
        tile,
        output_column_count,
        [&](const std::uint64_t output_index,
            const std::uint32_t tile_row,
            const std::uint32_t warp_column,
            const std::uint32_t output_column) {
            output_rows[output_index] = __fadd_rn(sums[tile_row][warp_column], bias[output_column]);
        });
}
