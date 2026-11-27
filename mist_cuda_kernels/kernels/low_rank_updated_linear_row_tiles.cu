#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "linear_dot_row_tiles.cuh"

union LowRankUpdateStaging {
    mist::ProjectionTileStaging<__nv_bfloat16, __nv_bfloat16> base;
    mist::ProjectionTileStaging<float, float> update;
};

extern "C" __global__ void __launch_bounds__(mist::projection_tile_threads)
    low_rank_updated_linear_row_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const low_rank_rows,
    const float* const up_weight,
    const double scale,
    const std::uint32_t input_column_count,
    const std::uint32_t output_column_count,
    const std::uint32_t rank,
    const std::uint32_t row_count,
    __nv_bfloat16* const output_rows)
{
    __shared__ __align__(16) LowRankUpdateStaging staging;
    const mist::ProjectionTile tile = mist::projection_tile(row_count, output_column_count);
    float bases[mist::projection_tile_rows][mist::projection_tile_columns_per_warp];
    float updates[mist::projection_tile_rows][mist::projection_tile_columns_per_warp];

    mist::accumulate_projection_tile(
        input_rows, weight, input_column_count, tile, staging.base, bases);
    mist::accumulate_projection_tile(
        low_rank_rows, up_weight, rank, tile, staging.update, updates);
    mist::store_projection_tile(
        tile,
        output_column_count,
        [&](const std::uint64_t output_index,
            const std::uint32_t tile_row,
            const std::uint32_t warp_column,
            const std::uint32_t) {
            output_rows[output_index] = __float2bfloat16_rn(__fmaf_rn(
                __double2float_rn(scale), updates[tile_row][warp_column], bases[tile_row][warp_column]));
        });
}
