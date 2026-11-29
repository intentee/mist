#ifndef MIST_LINEAR_DOT_ROW_TILES_CUH
#define MIST_LINEAR_DOT_ROW_TILES_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_pipeline.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "nvfp4.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t projection_tile_rows = MIST_PROJECTION_TILE_ROWS;
constexpr std::uint32_t projection_tile_warps = MIST_PROJECTION_TILE_WARPS;
constexpr std::uint32_t projection_tile_columns_per_warp = MIST_PROJECTION_TILE_COLUMNS_PER_WARP;
constexpr std::uint32_t projection_tile_threads = projection_tile_warps * threads_per_warp;
constexpr std::uint32_t projection_tile_columns =
    projection_tile_warps * projection_tile_columns_per_warp;
constexpr std::uint32_t projection_tile_staged_chunks = 3;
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

struct ProjectionOutputElement {
    std::uint64_t projection_output_offset;
    std::uint32_t output_column;
};

template <typename Input, typename WeightRows, std::uint32_t ChunkInputColumns>
struct ProjectionChunkStaging {
    static_assert(ChunkInputColumns % threads_per_warp == 0);

    Input inputs[projection_tile_rows][ChunkInputColumns];
    typename WeightRows::template Staged<ChunkInputColumns> weights;
};

template <typename Input, typename WeightRows, std::uint32_t ChunkInputColumns>
struct ProjectionTileStaging {
    ProjectionChunkStaging<Input, WeightRows, ChunkInputColumns> chunk_buffers[projection_tile_staged_chunks];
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

template <
    std::uint32_t Threads,
    std::uint32_t ChunkInputColumns,
    typename Element,
    std::uint32_t RowCapacity,
    std::uint32_t StagedRowElements>
__device__ inline void stage_rows_of_chunk(
    const Element* const rows,
    const RowCount row_count,
    const InputColumnCount input_column_count,
    const std::uint32_t chunk_first_column,
    Element (&staged)[RowCapacity][StagedRowElements])
{
    constexpr std::uint32_t vector_elements = sizeof(uint4) / sizeof(Element);
    constexpr std::uint32_t chunk_input_column_vectors = ChunkInputColumns / vector_elements;

    static_assert(ChunkInputColumns % vector_elements == 0);
    static_assert(StagedRowElements >= ChunkInputColumns);
    static_assert((StagedRowElements * sizeof(Element)) % sizeof(uint4) == 0);

    const std::uint32_t staged_vector_count = lesser(RowCapacity, row_count.value) * chunk_input_column_vectors;

    for (std::uint32_t vector_index = threadIdx.x; vector_index < staged_vector_count; vector_index += Threads) {
        const std::uint32_t row = vector_index / chunk_input_column_vectors;
        const std::uint32_t chunk_column = (vector_index % chunk_input_column_vectors) * vector_elements;
        const std::uint32_t input_column = chunk_first_column + chunk_column;
        const bool holds_data = input_column < input_column_count.value;

        __pipeline_memcpy_async(
            &staged[row][chunk_column],
            holds_data ? rows + ((static_cast<std::uint64_t>(row) * input_column_count.value) + input_column) : rows,
            sizeof(uint4),
            holds_data ? 0 : sizeof(uint4));
    }
}

template <typename Element, std::uint32_t RowCapacity, std::uint32_t ChunkInputColumns>
__device__ inline void stage_projection_chunk(
    const Element* const rows,
    const RowCount row_count,
    const InputColumnCount input_column_count,
    const std::uint32_t chunk_first_column,
    Element (&staged)[RowCapacity][ChunkInputColumns])
{
    stage_rows_of_chunk<projection_tile_threads, ChunkInputColumns>(
        rows, row_count, input_column_count, chunk_first_column, staged);
}

template <std::uint32_t ChunkInputColumns, std::uint32_t ChunkBuffers, typename StageChunk, typename AccumulateChunk>
__device__ inline void run_staged_chunk_pipeline(
    const std::uint32_t input_column_count,
    const StageChunk stage_chunk,
    const AccumulateChunk accumulate_chunk)
{
    for (std::uint32_t staged_chunk = 0; staged_chunk + 1 < ChunkBuffers; ++staged_chunk) {
        if (staged_chunk * ChunkInputColumns < input_column_count) {
            stage_chunk(staged_chunk * ChunkInputColumns, staged_chunk);
        } else {
            __pipeline_commit();
        }
    }

    for (std::uint32_t chunk_first_column = 0; chunk_first_column < input_column_count;
         chunk_first_column += ChunkInputColumns) {
        const std::uint32_t chunk_index = chunk_first_column / ChunkInputColumns;
        const std::uint32_t ahead_chunk_first_column =
            chunk_first_column + ((ChunkBuffers - 1) * ChunkInputColumns);

        if (ahead_chunk_first_column < input_column_count) {
            stage_chunk(
                ahead_chunk_first_column,
                (chunk_index + ChunkBuffers - 1) % ChunkBuffers);
        } else {
            __pipeline_commit();
        }

        __pipeline_wait_prior(ChunkBuffers - 1);
        __syncthreads();
        accumulate_chunk(chunk_first_column, chunk_index % ChunkBuffers);
        __syncthreads();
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
    for (std::uint32_t lane_input_column = 0; lane_input_column < projection_consecutive_input_columns_per_lane; ++lane_input_column) {
        widened_columns[lane_input_column] = widened(columns[lane_input_column]);
    }
}

template <typename Element>
struct ElementWeightRows {
    const Element* rows;

    template <std::uint32_t ChunkInputColumns>
    using Staged = Element[projection_tile_columns][ChunkInputColumns];

    template <std::uint32_t ChunkInputColumns>
    __device__ void stage(
        const ProjectionTile tile,
        const InputColumnCount input_column_count,
        const std::uint32_t chunk_first_column,
        Staged<ChunkInputColumns>& staged) const
    {
        stage_projection_chunk(
            rows + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value),
            RowCount {tile.column_count},
            input_column_count,
            chunk_first_column,
            staged);
    }

    template <std::uint32_t ChunkInputColumns>
    __device__ void load_lane_columns(
        const Staged<ChunkInputColumns>& staged,
        const std::uint32_t tile_column,
        const std::uint32_t chunk_column,
        float (&weights)[projection_consecutive_input_columns_per_lane]) const
    {
        load_lane_input_columns(staged[tile_column], chunk_column, weights);
    }
};

struct Nvfp4WeightRows {
    const std::uint8_t* packed_rows;
    const std::uint8_t* block_scale_rows;
    const Nvfp4BlockMultiplierByScaleCode* block_multiplier_by_scale_code;

    template <std::uint32_t ChunkInputColumns>
    struct Staged {
        static_assert(ChunkInputColumns % nvfp4_elements_per_block == 0);

        alignas(sizeof(uint4)) std::uint8_t packed[projection_tile_columns][ChunkInputColumns / nvfp4_elements_per_packed_byte];
        alignas(ChunkInputColumns / nvfp4_elements_per_block) std::uint8_t
            block_scales[projection_tile_columns][ChunkInputColumns / nvfp4_elements_per_block];
    };

    template <std::uint32_t ChunkInputColumns>
    __device__ void stage(
        const ProjectionTile tile,
        const InputColumnCount input_column_count,
        const std::uint32_t chunk_first_column,
        Staged<ChunkInputColumns>& staged) const
    {
        constexpr std::uint32_t chunk_block_count = ChunkInputColumns / nvfp4_elements_per_block;
        const std::uint32_t packed_row_bytes = input_column_count.value / nvfp4_elements_per_packed_byte;
        const std::uint32_t block_scale_row_bytes = input_column_count.value / nvfp4_elements_per_block;

        stage_projection_chunk(
            packed_rows + (static_cast<std::uint64_t>(tile.first_column) * packed_row_bytes),
            RowCount {tile.column_count},
            InputColumnCount {packed_row_bytes},
            chunk_first_column / nvfp4_elements_per_packed_byte,
            staged.packed);

        for (std::uint32_t tile_column = threadIdx.x; tile_column < projection_tile_columns;
             tile_column += projection_tile_threads) {
            const bool holds_data = tile_column < tile.column_count;

            __pipeline_memcpy_async(
                &staged.block_scales[tile_column][0],
                holds_data
                    ? block_scale_rows
                        + ((static_cast<std::uint64_t>(tile.first_column + tile_column) * block_scale_row_bytes)
                           + (chunk_first_column / nvfp4_elements_per_block))
                    : block_scale_rows,
                chunk_block_count,
                holds_data ? 0 : chunk_block_count);
        }
    }

    template <std::uint32_t ChunkInputColumns>
    __device__ void load_lane_columns(
        const Staged<ChunkInputColumns>& staged,
        const std::uint32_t tile_column,
        const std::uint32_t chunk_column,
        float (&weights)[projection_consecutive_input_columns_per_lane]) const
    {
        static_assert(nvfp4_elements_per_block % projection_consecutive_input_columns_per_lane == 0);

        const float block_multiplier =
            (*block_multiplier_by_scale_code)[staged.block_scales[tile_column][chunk_column / nvfp4_elements_per_block]];

#pragma unroll
        for (std::uint32_t byte_in_lane = 0;
             byte_in_lane < projection_consecutive_input_columns_per_lane / nvfp4_elements_per_packed_byte;
             ++byte_in_lane) {
            DequantizedPairWeights pair_weights;

            dequantize_e2m1_pair_to_bf16(
                decode_e2m1_pair(
                    staged.packed[tile_column][(chunk_column / nvfp4_elements_per_packed_byte) + byte_in_lane]),
                block_multiplier,
                pair_weights);

#pragma unroll
            for (std::uint32_t element_in_byte = 0; element_in_byte < nvfp4_elements_per_packed_byte; ++element_in_byte) {
                weights[(byte_in_lane * nvfp4_elements_per_packed_byte) + element_in_byte] =
                    pair_weights[element_in_byte];
            }
        }
    }
};

template <typename Input, typename WeightRows, std::uint32_t ChunkInputColumns>
__device__ inline void accumulate_projection_chunk(
    const WeightRows& weight_rows,
    const ProjectionChunkStaging<Input, WeightRows, ChunkInputColumns>& staging,
    const std::uint32_t chunk_first_column,
    const std::uint32_t input_column_count,
    const RowCount held_row_count,
    ProjectionLanePartialSums& sums)
{
    static_assert(ChunkInputColumns % projection_consecutive_input_columns_per_lane == 0);
    static_assert(
        projection_tile_chunk_input_columns % ChunkInputColumns == 0 ||
        ChunkInputColumns % projection_tile_chunk_input_columns == 0);

    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t warp_first_column = warp_first_tile_column();
    const std::uint32_t first_column_of_lane_in_staged_chunk =
        ((lane * projection_consecutive_input_columns_per_lane) + projection_tile_chunk_input_columns -
         (chunk_first_column % projection_tile_chunk_input_columns)) %
        projection_tile_chunk_input_columns;

    for (std::uint32_t chunk_column = first_column_of_lane_in_staged_chunk; chunk_column < ChunkInputColumns;
         chunk_column += projection_tile_chunk_input_columns) {
        if (chunk_first_column + chunk_column < input_column_count) {
            float weights[projection_tile_columns_per_warp][projection_consecutive_input_columns_per_lane];

#pragma unroll
            for (std::uint32_t warp_column = 0; warp_column < projection_tile_columns_per_warp;
                 ++warp_column) {
                weight_rows.load_lane_columns(
                    staging.weights, warp_first_column + warp_column, chunk_column, weights[warp_column]);
            }

#pragma unroll
            for (std::uint32_t tile_row = 0; tile_row < projection_tile_rows; ++tile_row) {
                if (tile_row < held_row_count.value) {
                    float inputs[projection_consecutive_input_columns_per_lane];

                    load_lane_input_columns(staging.inputs[tile_row], chunk_column, inputs);

#pragma unroll
                    for (std::uint32_t lane_input_column = 0; lane_input_column < projection_consecutive_input_columns_per_lane;
                         ++lane_input_column) {
#pragma unroll
                        for (std::uint32_t warp_column = 0;
                             warp_column < projection_tile_columns_per_warp;
                             ++warp_column) {
                            sums[tile_row][warp_column] = __fmaf_rn(
                                inputs[lane_input_column],
                                weights[warp_column][lane_input_column],
                                sums[tile_row][warp_column]);
                        }
                    }
                }
            }
        }
    }
}

template <typename Input, typename WeightRows, std::uint32_t ChunkInputColumns>
__device__ inline void accumulate_projection_tile(
    const Input* const input_rows,
    const WeightRows& weight_rows,
    const std::uint32_t input_column_count,
    const ProjectionTile tile,
    ProjectionTileStaging<Input, WeightRows, ChunkInputColumns>& staging,
    ProjectionLanePartialSums& sums)
{
#pragma unroll
    for (auto& row_sums : sums) {
#pragma unroll
        for (float& sum : row_sums) {
            sum = 0.0F;
        }
    }

    const auto stage_chunk = [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
        ProjectionChunkStaging<Input, WeightRows, ChunkInputColumns>& chunk = staging.chunk_buffers[buffer_index];

        stage_projection_chunk(
            input_rows + (static_cast<std::uint64_t>(tile.first_row) * input_column_count),
            RowCount {tile.row_count},
            InputColumnCount {input_column_count},
            chunk_first_column,
            chunk.inputs);
        weight_rows.stage(tile, InputColumnCount {input_column_count}, chunk_first_column, chunk.weights);
        __pipeline_commit();
    };

    const auto accumulate_chunks = [&](const RowCount held_row_count) {
        run_staged_chunk_pipeline<ChunkInputColumns, projection_tile_staged_chunks>(
            input_column_count,
            stage_chunk,
            [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
                accumulate_projection_chunk(
                    weight_rows,
                    staging.chunk_buffers[buffer_index],
                    chunk_first_column,
                    input_column_count,
                    held_row_count,
                    sums);
            });
    };

    if (tile.row_count == projection_tile_rows) {
        accumulate_chunks(RowCount {projection_tile_rows});
    } else {
        accumulate_chunks(RowCount {tile.row_count});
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
