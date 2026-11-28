#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "linear_dot_row_tiles.cuh"
#include "projection_output_segments.cuh"

extern "C" __global__ void __launch_bounds__(mist::projection_tile_threads) split_output_linear_row_tiles(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments)
{
    cudaGridDependencySynchronize();

    __shared__ __align__(16) mist::ProjectionTileStaging<__nv_bfloat16, mist::ElementWeightRows<__nv_bfloat16>, mist::projection_tile_chunk_input_columns>
        staging;
    const mist::ProjectionTile tile = mist::projection_tile(row_count.value, output_column_count.value);
    mist::ProjectionLanePartialSums partial_sums;
    mist::ProjectionLaneReducedSums reduced_sums;

    mist::accumulate_projection_tile(
        input_rows, mist::ElementWeightRows<__nv_bfloat16> {weight}, input_column_count.value, tile, staging, partial_sums);
    mist::reduce_scatter_projection_sums(partial_sums, reduced_sums);
    mist::store_projection_tile(
        tile,
        output_column_count.value,
        [&](const std::uint64_t output_index, const std::uint32_t lane_output, const std::uint32_t) {
            const mist::ProjectionOutputPlacement placement = mist::projection_output_placement(
                output_segments, static_cast<std::uint32_t>(output_index % output_column_count.value));

            placement.output_rows[((output_index / output_column_count.value) * placement.segment_column_count) + placement.segment_column] =
                __float2bfloat16_rn(reduced_sums[lane_output]);
        });
}
