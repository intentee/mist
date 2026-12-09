#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "linear_dot_row_tiles.cuh"
#include "reductions.cuh"

extern "C" __global__ void __launch_bounds__(mist::projection_tile_threads)
    low_rank_updated_linear_row_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const low_rank_rows,
    const float* const up_weight,
    const mist::LowRankUpdateScale scale,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::LowRankUpdateRank rank,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    __shared__ __align__(16) mist::ProjectionTileStaging<
        __nv_bfloat16,
        mist::ElementWeightRows<__nv_bfloat16>,
        mist::projection_tile_chunk_input_columns>
        base_staging;
    __shared__ __align__(16) mist::ProjectionTileStaging<float, mist::ElementWeightRows<float>, mist::threads_per_warp>
        update_staging;
    const mist::ProjectionTile tile = mist::projection_tile(row_count.value, output_column_count.value);
    mist::ProjectionLanePartialSums bases;
    mist::ProjectionLanePartialSums updates;
    mist::ProjectionLaneReducedSums lane_bases;
    mist::ProjectionLaneReducedSums lane_updates;

    mist::accumulate_projection_tile(
        input_rows,
        mist::ElementWeightRows<__nv_bfloat16> {weight},
        input_column_count.value,
        tile,
        base_staging,
        bases);
    mist::reduce_scatter_projection_sums(bases, lane_bases);
    mist::accumulate_projection_tile(
        low_rank_rows, mist::ElementWeightRows<float> {up_weight}, rank.value, tile, update_staging, updates);
    mist::reduce_scatter_projection_sums(updates, lane_updates);
    mist::store_projection_tile(
        tile,
        output_column_count.value,
        [&](const std::uint64_t projection_output_offset, const std::uint32_t lane_output, const std::uint32_t) {
            output_rows[projection_output_offset] = __float2bfloat16_rn(
                __fmaf_rn(__double2float_rn(scale.value), lane_updates[lane_output], lane_bases[lane_output]));
        });
}
