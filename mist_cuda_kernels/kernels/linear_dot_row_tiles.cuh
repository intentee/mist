#ifndef MIST_LINEAR_DOT_ROW_TILES_CUH
#define MIST_LINEAR_DOT_ROW_TILES_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_pipeline.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t projection_tile_rows = MIST_PROJECTION_TILE_ROWS;
constexpr std::uint32_t projection_tile_warps = MIST_PROJECTION_TILE_WARPS;
constexpr std::uint32_t projection_tile_columns_per_warp = MIST_PROJECTION_TILE_COLUMNS_PER_WARP;
constexpr std::uint32_t projection_tile_threads = projection_tile_warps * threads_per_warp;
constexpr std::uint32_t projection_tile_columns =
    projection_tile_warps * projection_tile_columns_per_warp;
constexpr std::uint32_t projection_tile_staged_chunks = 2;
constexpr std::uint32_t projection_tile_warp_outputs = projection_tile_rows * projection_tile_columns_per_warp;
constexpr std::uint32_t projection_tile_lane_outputs = projection_tile_warp_outputs / threads_per_warp;

static_assert(projection_tile_warp_outputs % threads_per_warp == 0);
static_assert((projection_tile_lane_outputs & (projection_tile_lane_outputs - 1)) == 0);

using ProjectionLanePartialSums = float[projection_tile_rows][projection_tile_columns_per_warp];
using ProjectionLaneReducedSums = float[projection_tile_lane_outputs];

template <std::uint32_t Count, unsigned int LaneMask>
struct WarpReduceScatter {
    __device__ static void apply(const float (&level_sums)[Count], ProjectionLaneReducedSums& reduced_sums)
    {
        const bool keeps_upper_half = (threadIdx.x & LaneMask) != 0U;
        float kept[Count / 2];

#pragma unroll
        for (std::uint32_t index = 0; index < Count / 2; ++index) {
            const float lower = level_sums[index];
            const float upper = level_sums[index + (Count / 2)];

            kept[index] = rounded_sum(
                keeps_upper_half ? upper : lower,
                __shfl_xor_sync(full_warp_mask, keeps_upper_half ? lower : upper, static_cast<int>(LaneMask)));
        }

        WarpReduceScatter<Count / 2, LaneMask / 2>::apply(kept, reduced_sums);
    }
};

template <std::uint32_t Count>
struct WarpReduceScatter<Count, 0U> {
    static_assert(Count == projection_tile_lane_outputs);

    __device__ static void apply(const float (&level_sums)[Count], ProjectionLaneReducedSums& reduced_sums)
    {
#pragma unroll
        for (std::uint32_t index = 0; index < Count; ++index) {
            reduced_sums[index] = level_sums[index];
        }
    }
};

static_assert(sizeof(uint4) == MIST_PROJECTION_TILE_VECTOR_LOAD_BYTES);

struct ProjectionTile {
    std::uint32_t first_row;
    std::uint32_t row_count;
    std::uint32_t first_column;
    std::uint32_t column_count;
};

template <typename Input, typename Weight, std::uint32_t ChunkInputColumns>
struct ProjectionChunkStaging {
    static_assert(ChunkInputColumns % threads_per_warp == 0);

    Input inputs[projection_tile_rows][ChunkInputColumns];
    Weight weights[projection_tile_columns][ChunkInputColumns];
};

template <typename Input, typename Weight, std::uint32_t ChunkInputColumns>
struct ProjectionTileStaging {
    ProjectionChunkStaging<Input, Weight, ChunkInputColumns> chunk_buffers[projection_tile_staged_chunks];
};

__device__ inline std::uint32_t lesser(const std::uint32_t left, const std::uint32_t right)
{
    return left < right ? left : right;
}

__device__ inline ProjectionTile projection_tile(
    const std::uint32_t row_count,
    const std::uint32_t output_column_count)
{
    const std::uint32_t first_row = blockIdx.x * projection_tile_rows;
    const std::uint32_t first_column = blockIdx.y * projection_tile_columns;

    return ProjectionTile {
        first_row,
        lesser(projection_tile_rows, row_count - first_row),
        first_column,
        lesser(projection_tile_columns, output_column_count - first_column),
    };
}

__device__ inline std::uint32_t warp_first_tile_column()
{
    return threadIdx.x / threads_per_warp * projection_tile_columns_per_warp;
}

template <typename Element, std::uint32_t RowCapacity, std::uint32_t ChunkInputColumns>
__device__ inline void stage_projection_chunk(
    const Element* const rows,
    const RowCount row_count,
    const InputColumnCount input_column_count,
    const std::uint32_t chunk_first_column,
    Element (&staged)[RowCapacity][ChunkInputColumns])
{
    constexpr std::uint32_t vector_elements = sizeof(uint4) / sizeof(Element);
    constexpr std::uint32_t chunk_vectors = ChunkInputColumns / vector_elements;

    static_assert(ChunkInputColumns % vector_elements == 0);

    for (std::uint32_t vector_index = threadIdx.x; vector_index < RowCapacity * chunk_vectors;
         vector_index += projection_tile_threads) {
        const std::uint32_t row = vector_index / chunk_vectors;
        const std::uint32_t chunk_column = (vector_index % chunk_vectors) * vector_elements;
        const std::uint32_t input_column = chunk_first_column + chunk_column;
        const bool holds_data = row < row_count.value && input_column < input_column_count.value;

        __pipeline_memcpy_async(
            &staged[row][chunk_column],
            holds_data ? rows + ((static_cast<std::uint64_t>(row) * input_column_count.value) + input_column) : rows,
            sizeof(uint4),
            holds_data ? 0 : sizeof(uint4));
    }
}

template <typename Element>
using LaneInputColumns = Element[projection_consecutive_input_columns_per_lane];

template <typename Element, std::uint32_t ChunkInputColumns>
__device__ inline void load_lane_input_columns(
    const Element (&staged_row)[ChunkInputColumns],
    const std::uint32_t chunk_column,
    float (&widened_columns)[projection_consecutive_input_columns_per_lane])
{
    LaneInputColumns<Element> columns;

    std::memcpy(
        &columns,
        __builtin_assume_aligned(&staged_row[chunk_column], sizeof(LaneInputColumns<Element>)),
        sizeof(LaneInputColumns<Element>));

#pragma unroll
    for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane; ++lane_column) {
        widened_columns[lane_column] = widened(columns[lane_column]);
    }
}

template <typename Input, typename Weight, std::uint32_t ChunkInputColumns>
__device__ inline void accumulate_projection_chunk(
    const ProjectionChunkStaging<Input, Weight, ChunkInputColumns>& staging,
    const std::uint32_t chunk_first_column,
    const std::uint32_t input_column_count,
    ProjectionLanePartialSums& sums)
{
    static_assert(ChunkInputColumns % projection_consecutive_input_columns_per_lane == 0);

    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t warp_first_column = warp_first_tile_column();

    for (std::uint32_t chunk_column = lane * projection_consecutive_input_columns_per_lane; chunk_column < ChunkInputColumns;
         chunk_column += projection_tile_chunk_input_columns) {
        if (chunk_first_column + chunk_column < input_column_count) {
            float inputs[projection_tile_rows][projection_consecutive_input_columns_per_lane];
            float weights[projection_tile_columns_per_warp][projection_consecutive_input_columns_per_lane];

#pragma unroll
            for (std::uint32_t tile_row = 0; tile_row < projection_tile_rows; ++tile_row) {
                load_lane_input_columns(staging.inputs[tile_row], chunk_column, inputs[tile_row]);
            }

#pragma unroll
            for (std::uint32_t warp_column = 0; warp_column < projection_tile_columns_per_warp;
                 ++warp_column) {
                load_lane_input_columns(
                    staging.weights[warp_first_column + warp_column], chunk_column, weights[warp_column]);
            }

#pragma unroll
            for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane; ++lane_column) {
#pragma unroll
                for (std::uint32_t tile_row = 0; tile_row < projection_tile_rows; ++tile_row) {
#pragma unroll
                    for (std::uint32_t warp_column = 0;
                         warp_column < projection_tile_columns_per_warp;
                         ++warp_column) {
                        sums[tile_row][warp_column] = __fmaf_rn(
                            inputs[tile_row][lane_column],
                            weights[warp_column][lane_column],
                            sums[tile_row][warp_column]);
                    }
                }
            }
        }
    }
}

template <typename Input, typename Weight, std::uint32_t ChunkInputColumns>
__device__ inline void accumulate_projection_tile(
    const Input* const input_rows,
    const Weight* const weight,
    const std::uint32_t input_column_count,
    const ProjectionTile tile,
    ProjectionTileStaging<Input, Weight, ChunkInputColumns>& staging,
    ProjectionLanePartialSums& sums)
{
#pragma unroll
    for (auto& row_sums : sums) {
#pragma unroll
        for (float& sum : row_sums) {
            sum = 0.0F;
        }
    }

    const auto stage_chunk = [&](const std::uint32_t chunk_first_column,
                                 ProjectionChunkStaging<Input, Weight, ChunkInputColumns>& chunk) {
        stage_projection_chunk(
            input_rows + (static_cast<std::uint64_t>(tile.first_row) * input_column_count),
            RowCount {tile.row_count},
            InputColumnCount {input_column_count},
            chunk_first_column,
            chunk.inputs);
        stage_projection_chunk(
            weight + (static_cast<std::uint64_t>(tile.first_column) * input_column_count),
            RowCount {tile.column_count},
            InputColumnCount {input_column_count},
            chunk_first_column,
            chunk.weights);
        __pipeline_commit();
    };

    for (std::uint32_t staged_chunk = 0; staged_chunk + 1 < projection_tile_staged_chunks; ++staged_chunk) {
        if (staged_chunk * ChunkInputColumns < input_column_count) {
            stage_chunk(staged_chunk * ChunkInputColumns, staging.chunk_buffers[staged_chunk]);
        } else {
            __pipeline_commit();
        }
    }

    for (std::uint32_t chunk_first_column = 0; chunk_first_column < input_column_count;
         chunk_first_column += ChunkInputColumns) {
        const std::uint32_t chunk_index = chunk_first_column / ChunkInputColumns;
        const std::uint32_t ahead_chunk_first_column =
            chunk_first_column + ((projection_tile_staged_chunks - 1) * ChunkInputColumns);

        if (ahead_chunk_first_column < input_column_count) {
            stage_chunk(
                ahead_chunk_first_column,
                staging.chunk_buffers[(chunk_index + projection_tile_staged_chunks - 1) % projection_tile_staged_chunks]);
        } else {
            __pipeline_commit();
        }

        __pipeline_wait_prior(projection_tile_staged_chunks - 1);
        __syncthreads();
        accumulate_projection_chunk(
            staging.chunk_buffers[chunk_index % projection_tile_staged_chunks],
            chunk_first_column,
            input_column_count,
            sums);
        __syncthreads();
    }

}

__device__ inline void reduce_scatter_projection_sums(
    const ProjectionLanePartialSums& partial_sums,
    ProjectionLaneReducedSums& reduced_sums)
{
    float warp_sums[projection_tile_warp_outputs];

#pragma unroll
    for (std::uint32_t warp_output = 0; warp_output < projection_tile_warp_outputs; ++warp_output) {
        warp_sums[warp_output] =
            partial_sums[warp_output / projection_tile_columns_per_warp][warp_output % projection_tile_columns_per_warp];
    }

    WarpReduceScatter<projection_tile_warp_outputs, threads_per_warp / 2>::apply(warp_sums, reduced_sums);
}

template <typename Store>
__device__ inline void store_projection_tile(
    const ProjectionTile tile,
    const std::uint32_t output_column_count,
    const Store store)
{
    const std::uint32_t warp_first_column = warp_first_tile_column();
    const std::uint32_t lane = threadIdx.x % threads_per_warp;

#pragma unroll
    for (std::uint32_t lane_output = 0; lane_output < projection_tile_lane_outputs; ++lane_output) {
        const std::uint32_t warp_output = (lane * projection_tile_lane_outputs) + lane_output;
        const std::uint32_t tile_row = warp_output / projection_tile_columns_per_warp;
        const std::uint32_t warp_column = warp_output % projection_tile_columns_per_warp;

        if (tile_row < tile.row_count && warp_first_column + warp_column < tile.column_count) {
            const std::uint32_t output_column = tile.first_column + warp_first_column + warp_column;

            store(
                (static_cast<std::uint64_t>(tile.first_row + tile_row) * output_column_count) + output_column,
                lane_output,
                output_column);
        }
    }
}
}

#endif
