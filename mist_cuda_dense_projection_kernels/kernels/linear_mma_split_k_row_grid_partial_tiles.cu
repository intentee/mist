#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "multiprocessor_occupancy.cuh"

namespace {

struct SplitKCount {
    std::uint32_t value;
};

}

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::Bf16MmaRowGridTileShape::Staging);

extern "C" __global__ void __launch_bounds__(
    mist::Bf16MmaRowGridTileShape::threads,
    mist::multiprocessor_blocks_by_shared_memory(sizeof(mist::Bf16MmaRowGridTileShape::Staging)))
    linear_mma_split_k_row_grid_partial_tiles(
        const __nv_bfloat16* const input_rows,
        const mist::WeightRows<const __nv_bfloat16> weight,
        const mist::InputColumnCount input_column_count,
        const mist::OutputColumnCount output_column_count,
        const mist::RowCount row_count,
        const SplitKCount split_k,
        float* const partial_sums)
{
    using Shape = mist::Bf16MmaRowGridTileShape;

    extern __shared__ __align__(16) Shape::Staging staging[];

    const std::uint32_t row_tile = blockIdx.x / split_k.value;
    const std::uint32_t segment = blockIdx.x % split_k.value;
    const mist::ProjectionTile tile = mist::mma_projection_tile_at<Shape>(
        mist::ProjectionTileIndex {row_tile, blockIdx.y}, row_count.value, output_column_count.value);
    const mist::MmaChainSegmentation segments =
        mist::mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
    const std::uint32_t first_k_group = mist::lesser(segment * segments.k_groups_per_segment, segments.k_group_count);
    const std::uint32_t end_k_group =
        mist::lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);

    typename Shape::Accumulators segment_accumulators;
    mist::accumulate_row_grid_tile_k_segment<Shape>(
        input_rows,
        weight,
        input_column_count,
        tile,
        mist::RowGridKSegmentRange {first_k_group, end_k_group},
        staging[0],
        segment_accumulators);

    if (!mist::thread_is_in_row_grid_staging_warp<Shape>()) {
        const std::uint64_t split_stride =
            static_cast<std::uint64_t>(row_count.value) * static_cast<std::uint64_t>(output_column_count.value);
        float* const split_partials = partial_sums + (static_cast<std::uint64_t>(segment) * split_stride);

        mist::store_row_grid_tile<Shape>(
            tile,
            output_column_count.value,
            segment_accumulators,
            mist::ProjectionOutputStore {
                mist::SumAsOutputValue {},
                [split_partials](const mist::ProjectionOutputElement element, const float value) {
                    split_partials[element.projection_output_offset] = value;
                },
            });
    }
}
