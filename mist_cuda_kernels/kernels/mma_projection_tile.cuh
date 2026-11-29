#ifndef MIST_MMA_PROJECTION_TILE_CUH
#define MIST_MMA_PROJECTION_TILE_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>

#include <cute/arch/mma_sm120.hpp>
#include <cute/arch/mma_sm80.hpp>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t mma_output_columns_per_warp = MIST_MMA_OUTPUT_COLUMNS_PER_WARP;
constexpr std::uint32_t mma_chain_segment_count = MIST_MMA_CHAIN_SEGMENT_COUNT;
constexpr std::uint32_t mma_k_group_row_bytes = MIST_MMA_K_GROUP_ROW_BYTES;
constexpr std::uint32_t mma_lanes_per_quad = 4;
constexpr std::uint32_t mma_quads_per_warp = threads_per_warp / mma_lanes_per_quad;
constexpr std::uint32_t mma_activation_rows_per_fragment = MIST_MMA_ACTIVATION_ROWS_PER_FRAGMENT;
constexpr std::uint32_t mma_fragment_accumulators_per_lane = 4;

static_assert(mma_output_columns_per_warp == 2 * mma_quads_per_warp);
static_assert(mma_activation_rows_per_fragment == mma_quads_per_warp);

struct MmaChainSegmentation {
    std::uint32_t k_group_count;
    std::uint32_t k_groups_per_segment;
};

__device__ inline bool chain_segment_is_nonempty(const MmaChainSegmentation segments, const std::uint32_t segment)
{
    return segment * segments.k_groups_per_segment < segments.k_group_count;
}

template <typename Element>
__device__ inline MmaChainSegmentation mma_chain_segmentation_of(const InputColumnCount input_column_count)
{
    constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    const std::uint32_t k_group_count = (input_column_count.value + k_group_input_columns - 1) / k_group_input_columns;

    return MmaChainSegmentation {
        k_group_count,
        (k_group_count + mma_chain_segment_count - 1) / mma_chain_segment_count,
    };
}

enum class MmaTileKind : std::uint8_t {
    RowGrid,
    Tall,
    Short,
};

struct MmaLaneOperandWords {
    std::uint32_t lower_k_half_word;
    std::uint32_t upper_k_half_word;
};

template <
    typename Element,
    typename Instruction,
    std::uint32_t RowFragmentsPerWarp,
    std::uint32_t WarpsAlongRows,
    std::uint32_t WarpsAlongOutputColumns,
    std::uint32_t ChunkInputColumnBytes,
    std::uint32_t ChunkBuffers>
struct MmaRowGridTileShape {
    using StagedElement = Element;
    using MmaInstruction = Instruction;

    static constexpr MmaTileKind kind = MmaTileKind::RowGrid;
    static constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    static constexpr std::uint32_t k_group_input_columns_per_lane = k_group_input_columns / mma_lanes_per_quad;
    static constexpr std::uint32_t chunk_input_columns = ChunkInputColumnBytes / sizeof(Element);

    static_assert(ChunkInputColumnBytes % mma_k_group_row_bytes == 0);

    static constexpr std::uint32_t row_fragments = RowFragmentsPerWarp;
    static constexpr std::uint32_t rows_per_warp = RowFragmentsPerWarp * mma_activation_rows_per_fragment;
    static constexpr std::uint32_t rows = rows_per_warp * WarpsAlongRows;
    static constexpr std::uint32_t warps_along_output_columns = WarpsAlongOutputColumns;
    static constexpr std::uint32_t columns = WarpsAlongOutputColumns * mma_output_columns_per_warp;
    static constexpr std::uint32_t chunk_buffer_count = ChunkBuffers;
    static constexpr std::uint32_t threads = WarpsAlongOutputColumns * WarpsAlongRows * threads_per_warp;
    static constexpr std::uint32_t staged_row_stride_elements = chunk_input_columns + (sizeof(uint4) / sizeof(Element));

    using Accumulators = float[RowFragmentsPerWarp][mma_fragment_accumulators_per_lane];

    struct ChunkStaging {
        Element inputs[rows][staged_row_stride_elements];
        Element weights[columns][staged_row_stride_elements];
    };

    struct Staging {
        ChunkStaging chunk_buffers[ChunkBuffers];
    };
};

template <typename Element, typename Instruction, std::uint32_t RowFragments, std::uint32_t KGroupsPerRegisterBatch>
struct MmaTallTileShape {
    using StagedElement = Element;
    using MmaInstruction = Instruction;

    static constexpr MmaTileKind kind = MmaTileKind::Tall;
    static constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    static constexpr std::uint32_t k_group_input_columns_per_lane = k_group_input_columns / mma_lanes_per_quad;
    static constexpr std::uint32_t row_fragments = RowFragments;
    static constexpr std::uint32_t rows = RowFragments * mma_activation_rows_per_fragment;
    static constexpr std::uint32_t columns = mma_output_columns_per_warp;
    static constexpr std::uint32_t threads = mma_chain_segment_count * threads_per_warp;
    static constexpr std::uint32_t k_groups_per_register_batch = KGroupsPerRegisterBatch;

    using Accumulators = float[RowFragments][mma_fragment_accumulators_per_lane];

    struct KGroupOperands {
        MmaLaneOperandWords weights_of_output_column;
        MmaLaneOperandWords weights_of_output_column_plus_8;
        MmaLaneOperandWords inputs_of_row_fragments[RowFragments];
    };

    struct Staging {
        float segment_sums[mma_chain_segment_count][RowFragments][threads_per_warp][mma_fragment_accumulators_per_lane];
    };
};

template <typename Element, typename Instruction, std::uint32_t ChunkInputColumnBytes>
struct MmaShortTileShape {
    using StagedElement = Element;
    using MmaInstruction = Instruction;

    static constexpr MmaTileKind kind = MmaTileKind::Short;
    static constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    static constexpr std::uint32_t k_group_input_columns_per_lane = k_group_input_columns / mma_lanes_per_quad;
    static constexpr std::uint32_t chunk_input_columns = ChunkInputColumnBytes / sizeof(Element);
    static constexpr std::uint32_t k_groups_per_chunk = ChunkInputColumnBytes / mma_k_group_row_bytes;
    static constexpr std::uint32_t vector_elements = sizeof(uint4) / sizeof(Element);
    static constexpr std::uint32_t chunk_input_column_vectors = chunk_input_columns / vector_elements;
    static constexpr std::uint32_t staged_row_stride_elements = chunk_input_columns + vector_elements;
    static constexpr std::uint32_t row_fragments = 1;
    static constexpr std::uint32_t rows = mma_activation_rows_per_fragment;
    static constexpr std::uint32_t columns = mma_output_columns_per_warp;
    static constexpr std::uint32_t threads = mma_chain_segment_count * threads_per_warp;

    static_assert(ChunkInputColumnBytes % mma_k_group_row_bytes == 0);

    using Accumulators = float[1][mma_fragment_accumulators_per_lane];
    using ChunkInputWords = MmaLaneOperandWords[k_groups_per_chunk];
    using StagedChunkWeights = Element[mma_chain_segment_count][columns][staged_row_stride_elements];

    struct Staging {
        StagedChunkWeights weights[2];
        float segment_sums[mma_chain_segment_count][1][threads_per_warp][mma_fragment_accumulators_per_lane];
    };
};

template <typename Element>
__device__ inline MmaLaneOperandWords mma_lane_operand_words(const Element* const columns)
{
    MmaLaneOperandWords pair {};

    std::memcpy(&pair, __builtin_assume_aligned(columns, sizeof(MmaLaneOperandWords)), sizeof(MmaLaneOperandWords));

    return pair;
}

template <typename Shape>
__device__ inline void multiply_accumulate_mma_k_group(
    const MmaLaneOperandWords weights_of_output_column,
    const MmaLaneOperandWords weights_of_output_column_plus_8,
    const MmaLaneOperandWords inputs_of_row,
    float (&fragment_accumulators)[mma_fragment_accumulators_per_lane])
{
    Shape::MmaInstruction::fma(
        fragment_accumulators[0],
        fragment_accumulators[1],
        fragment_accumulators[2],
        fragment_accumulators[3],
        weights_of_output_column.lower_k_half_word,
        weights_of_output_column_plus_8.lower_k_half_word,
        weights_of_output_column.upper_k_half_word,
        weights_of_output_column_plus_8.upper_k_half_word,
        inputs_of_row.lower_k_half_word,
        inputs_of_row.upper_k_half_word,
        fragment_accumulators[0],
        fragment_accumulators[1],
        fragment_accumulators[2],
        fragment_accumulators[3]);
}

template <typename Accumulators>
__device__ inline void set_to_zero(Accumulators& accumulators)
{
#pragma unroll
    for (auto& fragment_accumulators : accumulators) {
#pragma unroll
        for (float& accumulator : fragment_accumulators) {
            accumulator = 0.0F;
        }
    }
}

template <typename Accumulators>
__device__ inline void move_segment_into_running_sum(Accumulators& segment_accumulators, Accumulators& running_sum_of_segments)
{
#pragma unroll
    for (std::uint32_t fragment = 0; fragment < sizeof(Accumulators) / sizeof(segment_accumulators[0]); ++fragment) {
#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
            running_sum_of_segments[fragment][accumulator] = __fadd_rn(
                running_sum_of_segments[fragment][accumulator], segment_accumulators[fragment][accumulator]);
            segment_accumulators[fragment][accumulator] = 0.0F;
        }
    }
}

template <typename Shape>
__device__ inline ProjectionTile mma_projection_tile_of_thread_block(
    const std::uint32_t row_count,
    const std::uint32_t output_column_count)
{
    const std::uint32_t first_row = blockIdx.x * Shape::rows;
    const std::uint32_t first_column = blockIdx.y * Shape::columns;

    return ProjectionTile {
        first_row,
        lesser(Shape::rows, row_count - first_row),
        first_column,
        lesser(Shape::columns, output_column_count - first_column),
    };
}

template <typename Shape>
__device__ inline void accumulate_row_grid_chunk(
    const typename Shape::ChunkStaging& staging,
    const std::uint32_t chunk_first_column,
    const InputColumnCount input_column_count,
    const RowCount held_row_count,
    const MmaChainSegmentation segments,
    typename Shape::Accumulators& segment_accumulators,
    typename Shape::Accumulators& running_sum_of_segments)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_input_column = (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane;
    const std::uint32_t warp = threadIdx.x / threads_per_warp;
    const std::uint32_t warp_first_output_column = (warp % Shape::warps_along_output_columns) * mma_output_columns_per_warp;
    const std::uint32_t warp_first_input_row = (warp / Shape::warps_along_output_columns) * Shape::rows_per_warp;

#pragma unroll
    for (std::uint32_t group_first_column = 0; group_first_column < Shape::chunk_input_columns;
         group_first_column += Shape::k_group_input_columns) {
        if (chunk_first_column + group_first_column < input_column_count.value) {
            const std::uint32_t group = (chunk_first_column + group_first_column) / Shape::k_group_input_columns;

            if (group != 0 && group % segments.k_groups_per_segment == 0) {
                move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
            }

            const std::uint32_t column = group_first_column + lane_first_input_column;
            const MmaLaneOperandWords weights_of_output_column =
                mma_lane_operand_words(&staging.weights[warp_first_output_column + quad][column]);
            const MmaLaneOperandWords weights_of_output_column_plus_8 =
                mma_lane_operand_words(&staging.weights[warp_first_output_column + quad + mma_quads_per_warp][column]);

#pragma unroll
            for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
                if (warp_first_input_row + (row_fragment * mma_activation_rows_per_fragment) < held_row_count.value) {
                    multiply_accumulate_mma_k_group<Shape>(
                        weights_of_output_column,
                        weights_of_output_column_plus_8,
                        mma_lane_operand_words(&staging.inputs[warp_first_input_row + (row_fragment * mma_activation_rows_per_fragment)
                                                      + quad][column]),
                        segment_accumulators[row_fragment]);
                }
            }
        }
    }
}

template <typename Shape>
__device__ inline void accumulate_row_grid_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile,
    typename Shape::Staging& staging,
    typename Shape::Accumulators& running_sum_of_segments)
{
    const MmaChainSegmentation segments = mma_chain_segmentation_of<typename Shape::StagedElement>(input_column_count);
    typename Shape::Accumulators segment_accumulators;

    set_to_zero(segment_accumulators);
    set_to_zero(running_sum_of_segments);

    const auto stage_weights = [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
        stage_rows_of_chunk<Shape::threads, Shape::chunk_input_columns>(
            weight_rows.elements + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value),
            RowCount {tile.column_count},
            input_column_count,
            chunk_first_column,
            staging.chunk_buffers[buffer_index].weights);
    };
    const auto stage_inputs = [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
        stage_rows_of_chunk<Shape::threads, Shape::chunk_input_columns>(
            input_rows + (static_cast<std::uint64_t>(tile.first_row) * input_column_count.value),
            RowCount {tile.row_count},
            input_column_count,
            chunk_first_column,
            staging.chunk_buffers[buffer_index].inputs);
    };
    constexpr std::uint32_t prefetched_chunk_columns = (Shape::chunk_buffer_count - 1) * Shape::chunk_input_columns;

    for (std::uint32_t chunk_first_column = 0;
         chunk_first_column < prefetched_chunk_columns && chunk_first_column < input_column_count.value;
         chunk_first_column += Shape::chunk_input_columns) {
        stage_weights(chunk_first_column, chunk_first_column / Shape::chunk_input_columns);
    }

    cudaGridDependencySynchronize();

    const auto stage_chunk = [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
        if (chunk_first_column >= prefetched_chunk_columns) {
            stage_weights(chunk_first_column, buffer_index);
        }

        stage_inputs(chunk_first_column, buffer_index);
        __pipeline_commit();
    };

    run_staged_chunk_pipeline<Shape::chunk_input_columns, Shape::chunk_buffer_count>(
        input_column_count.value,
        stage_chunk,
        [&](const std::uint32_t chunk_first_column, const std::uint32_t buffer_index) {
            accumulate_row_grid_chunk<Shape>(
                staging.chunk_buffers[buffer_index],
                chunk_first_column,
                input_column_count,
                RowCount {tile.row_count},
                segments,
                segment_accumulators,
                running_sum_of_segments);
        });
    move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
}

template <typename Shape, typename Store>
__device__ inline void store_row_grid_tile(
    const ProjectionTile tile,
    const std::uint32_t output_column_count,
    const typename Shape::Accumulators& accumulators,
    const Store store)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_row_in_fragment = (lane % mma_lanes_per_quad) * 2;
    const std::uint32_t warp = threadIdx.x / threads_per_warp;
    const std::uint32_t warp_first_output_column = (warp % Shape::warps_along_output_columns) * mma_output_columns_per_warp;
    const std::uint32_t warp_first_row = (warp / Shape::warps_along_output_columns) * Shape::rows_per_warp;

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        const float (&fragment_accumulators)[mma_fragment_accumulators_per_lane] = accumulators[row_fragment];

#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
            const std::uint32_t tile_output_column =
                warp_first_output_column + quad + ((accumulator / 2) * mma_quads_per_warp);
            const std::uint32_t tile_row = warp_first_row + (row_fragment * mma_activation_rows_per_fragment)
                + lane_first_row_in_fragment + (accumulator % 2);

            if (tile_row < tile.row_count && tile_output_column < tile.column_count) {
                const std::uint32_t output_column = tile.first_column + tile_output_column;

                store(
                    ProjectionOutputElement {
                        (static_cast<std::uint64_t>(tile.first_row + tile_row) * output_column_count) + output_column,
                        output_column},
                    fragment_accumulators[accumulator]);
            }
        }
    }
}

template <typename Element>
__device__ inline MmaLaneOperandWords loaded_mma_lane_operand_words(
    const Element* const row,
    const std::uint32_t lane_input_column,
    const InputColumnCount input_column_count)
{
    return lane_input_column < input_column_count.value ? mma_lane_operand_words(row + lane_input_column) : MmaLaneOperandWords {};
}

template <typename Store>
__device__ inline void store_mma_fragment(
    const ProjectionTile tile,
    const OutputColumnCount output_column_count,
    const std::uint32_t row_fragment,
    const float (&fragment_accumulators)[mma_fragment_accumulators_per_lane],
    const Store store)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_row_in_fragment = (lane % mma_lanes_per_quad) * 2;

#pragma unroll
    for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
        const std::uint32_t tile_output_column = quad + ((accumulator / 2) * mma_quads_per_warp);
        const std::uint32_t tile_row = (row_fragment * mma_activation_rows_per_fragment) + lane_first_row_in_fragment + (accumulator % 2);

        if (tile_row < tile.row_count && tile_output_column < tile.column_count) {
            const std::uint32_t output_column = tile.first_column + tile_output_column;

            store(
                ProjectionOutputElement {
                    (static_cast<std::uint64_t>(tile.first_row + tile_row) * output_column_count.value) + output_column,
                    output_column},
                fragment_accumulators[accumulator]);
        }
    }
}

template <typename Shape>
__device__ inline void stage_segment_sums(
    typename Shape::Staging& staging,
    const typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t segment = threadIdx.x / threads_per_warp;

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
            staging.segment_sums[segment][row_fragment][lane][accumulator] =
                segment_accumulators[row_fragment][accumulator];
        }
    }
}

template <typename Shape, typename Store>
__device__ inline void sum_staged_segments_and_store(
    const typename Shape::Staging& staging,
    const MmaChainSegmentation segments,
    const ProjectionTile tile,
    const OutputColumnCount output_column_count,
    const Store store)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t in_bounds_row_fragment_count = (tile.row_count + mma_activation_rows_per_fragment - 1) / mma_activation_rows_per_fragment;

    for (std::uint32_t row_fragment = threadIdx.x / threads_per_warp; row_fragment < in_bounds_row_fragment_count;
         row_fragment += mma_chain_segment_count) {
        float sums_of_segments[mma_fragment_accumulators_per_lane] {};

        for (std::uint32_t summed_segment = 0; summed_segment < mma_chain_segment_count; ++summed_segment) {
            if (chain_segment_is_nonempty(segments, summed_segment)) {
#pragma unroll
                for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
                    sums_of_segments[accumulator] = __fadd_rn(
                        sums_of_segments[accumulator],
                        staging.segment_sums[summed_segment][row_fragment][lane][accumulator]);
                }
            }
        }

        store_mma_fragment(tile, output_column_count, row_fragment, sums_of_segments, store);
    }
}

template <typename Shape>
struct TallTileLaneLayout {
    const typename Shape::StagedElement* weights_of_output_column;
    const typename Shape::StagedElement* weights_of_output_column_plus_8;
    const typename Shape::StagedElement* inputs_of_row_fragments[Shape::row_fragments];
    std::uint32_t in_bounds_row_fragment_count;
    std::uint32_t lane_first_input_column;
};

template <typename Shape>
__device__ inline TallTileLaneLayout<Shape> tall_tile_lane_layout(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const auto row_of = [&](const typename Shape::StagedElement* const rows, const std::uint32_t row) {
        return rows + (static_cast<std::uint64_t>(row) * input_column_count.value);
    };
    TallTileLaneLayout<Shape> operand_rows {
        row_of(weight_rows.elements, tile.first_column + lesser(quad, tile.column_count - 1)),
        row_of(
            weight_rows.elements,
            tile.first_column + lesser(quad + mma_quads_per_warp, tile.column_count - 1)),
        {},
        (tile.row_count + mma_activation_rows_per_fragment - 1) / mma_activation_rows_per_fragment,
        (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane,
    };

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        operand_rows.inputs_of_row_fragments[row_fragment] = row_of(
            input_rows,
            tile.first_row + lesser((row_fragment * mma_activation_rows_per_fragment) + quad, tile.row_count - 1));
    }

    return operand_rows;
}

template <typename Shape>
__device__ inline void load_k_group_weights(
    const TallTileLaneLayout<Shape>& operand_rows,
    const std::uint32_t group,
    const InputColumnCount input_column_count,
    typename Shape::KGroupOperands& operands)
{
    const std::uint32_t lane_input_column = (group * Shape::k_group_input_columns) + operand_rows.lane_first_input_column;

    operands.weights_of_output_column = loaded_mma_lane_operand_words(operand_rows.weights_of_output_column, lane_input_column, input_column_count);
    operands.weights_of_output_column_plus_8 =
        loaded_mma_lane_operand_words(operand_rows.weights_of_output_column_plus_8, lane_input_column, input_column_count);
}

template <typename Shape>
__device__ inline void load_k_group_inputs(
    const TallTileLaneLayout<Shape>& operand_rows,
    const std::uint32_t group,
    const InputColumnCount input_column_count,
    typename Shape::KGroupOperands& operands)
{
    const std::uint32_t lane_input_column = (group * Shape::k_group_input_columns) + operand_rows.lane_first_input_column;

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        if (row_fragment < operand_rows.in_bounds_row_fragment_count) {
            operands.inputs_of_row_fragments[row_fragment] =
                loaded_mma_lane_operand_words(operand_rows.inputs_of_row_fragments[row_fragment], lane_input_column, input_column_count);
        }
    }
}

template <typename Shape>
__device__ inline void multiply_accumulate_k_group_batch(
    const typename Shape::KGroupOperands (&operands)[Shape::k_groups_per_register_batch],
    const std::uint32_t batch_k_groups_in_segment,
    const std::uint32_t in_bounds_row_fragment_count,
    typename Shape::Accumulators& segment_accumulators)
{
#pragma unroll
    for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
            if (batch_group < batch_k_groups_in_segment && row_fragment < in_bounds_row_fragment_count) {
                multiply_accumulate_mma_k_group<Shape>(
                    operands[batch_group].weights_of_output_column,
                    operands[batch_group].weights_of_output_column_plus_8,
                    operands[batch_group].inputs_of_row_fragments[row_fragment],
                    segment_accumulators[row_fragment]);
            }
        }
    }
}

template <typename Shape, typename Store>
__device__ inline void project_tall_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    using KGroupOperands = typename Shape::KGroupOperands;

    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<typename Shape::StagedElement>(input_column_count);
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const TallTileLaneLayout<Shape> operand_rows =
        tall_tile_lane_layout<Shape>(input_rows, weight_rows, input_column_count, tile);
    typename Shape::Accumulators segment_accumulators;
    KGroupOperands next_operands[Shape::k_groups_per_register_batch];

    set_to_zero(segment_accumulators);

#pragma unroll
    for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
        load_k_group_weights(operand_rows, first_k_group + batch_group, input_column_count, next_operands[batch_group]);
    }

    cudaGridDependencySynchronize();

#pragma unroll
    for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
        load_k_group_inputs(operand_rows, first_k_group + batch_group, input_column_count, next_operands[batch_group]);
    }

    for (std::uint32_t batch_first_group = first_k_group; batch_first_group < end_k_group;
         batch_first_group += Shape::k_groups_per_register_batch) {
        KGroupOperands operands[Shape::k_groups_per_register_batch];
        const std::uint32_t next_batch_first_group = batch_first_group + Shape::k_groups_per_register_batch;

#pragma unroll
        for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
            operands[batch_group] = next_operands[batch_group];

            if (next_batch_first_group < end_k_group) {
                load_k_group_weights(
                    operand_rows, next_batch_first_group + batch_group, input_column_count, next_operands[batch_group]);
                load_k_group_inputs(
                    operand_rows, next_batch_first_group + batch_group, input_column_count, next_operands[batch_group]);
            }
        }

        multiply_accumulate_k_group_batch<Shape>(
            operands, end_k_group - batch_first_group, operand_rows.in_bounds_row_fragment_count, segment_accumulators);
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

template <typename Shape>
__device__ inline void stage_chunk_of_every_segment(
    const WeightRows<const typename Shape::StagedElement> tile_weight_rows,
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    const std::uint32_t chunk,
    typename Shape::StagedChunkWeights& staged_weights)
{
    const std::uint32_t segment_columns = segments.k_groups_per_segment * Shape::k_group_input_columns;
    constexpr std::uint32_t staged_vector_count = mma_chain_segment_count * Shape::columns * Shape::chunk_input_column_vectors;

    for (std::uint32_t vector_index = threadIdx.x; vector_index < staged_vector_count; vector_index += Shape::threads) {
        const std::uint32_t staged_segment = vector_index / (Shape::columns * Shape::chunk_input_column_vectors);
        const std::uint32_t row = (vector_index / Shape::chunk_input_column_vectors) % Shape::columns;
        const std::uint32_t chunk_column = (vector_index % Shape::chunk_input_column_vectors) * Shape::vector_elements;
        const std::uint32_t segment_first_column = staged_segment * segment_columns;
        const std::uint32_t column = segment_first_column + (chunk * Shape::chunk_input_columns) + chunk_column;
        const bool holds_data = row < tile.column_count
            && column < lesser(segment_first_column + segment_columns, input_column_count.value);

        __pipeline_memcpy_async(
            &staged_weights[staged_segment][row][chunk_column],
            holds_data
                ? tile_weight_rows.elements + ((static_cast<std::uint64_t>(row) * input_column_count.value) + column)
                : tile_weight_rows.elements,
            sizeof(uint4),
            holds_data ? 0 : sizeof(uint4));
    }

    __pipeline_commit();
}

template <typename Shape>
__device__ inline void load_chunk_inputs(
    const typename Shape::StagedElement* const inputs_of_row,
    const std::uint32_t lane_first_input_column_of_chunk,
    const InputColumnCount input_column_count,
    typename Shape::ChunkInputWords& inputs)
{
#pragma unroll
    for (std::uint32_t chunk_group = 0; chunk_group < Shape::k_groups_per_chunk; ++chunk_group) {
        inputs[chunk_group] = loaded_mma_lane_operand_words(
            inputs_of_row, lane_first_input_column_of_chunk + (chunk_group * Shape::k_group_input_columns), input_column_count);
    }
}

template <typename Shape>
__device__ inline void multiply_accumulate_staged_chunk(
    const typename Shape::StagedChunkWeights& staged_weights,
    const typename Shape::ChunkInputWords& inputs,
    const std::uint32_t batch_k_groups_in_segment,
    typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t segment = threadIdx.x / threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_input_column = (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane;

#pragma unroll
    for (std::uint32_t chunk_group = 0; chunk_group < Shape::k_groups_per_chunk; ++chunk_group) {
        if (chunk_group < batch_k_groups_in_segment) {
            const std::uint32_t column = (chunk_group * Shape::k_group_input_columns) + lane_first_input_column;

            multiply_accumulate_mma_k_group<Shape>(
                mma_lane_operand_words(&staged_weights[segment][quad][column]),
                mma_lane_operand_words(&staged_weights[segment][quad + mma_quads_per_warp][column]),
                inputs[chunk_group],
                segment_accumulators[0]);
        }
    }
}

template <typename Shape, typename Store>
__device__ inline void project_short_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    using ChunkInputWords = typename Shape::ChunkInputWords;

    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const MmaChainSegmentation segments = mma_chain_segmentation_of<typename Shape::StagedElement>(input_column_count);
    const std::uint32_t segment_columns = segments.k_groups_per_segment * Shape::k_group_input_columns;
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const std::uint32_t chunk_count = (segment_columns + Shape::chunk_input_columns - 1) / Shape::chunk_input_columns;
    const std::uint32_t first_lane_column =
        (first_k_group * Shape::k_group_input_columns) + ((lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane);
    const WeightRows<const typename Shape::StagedElement> tile_weight_rows {
        weight_rows.elements + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value)};
    const typename Shape::StagedElement* const inputs_of_row = input_rows
        + (static_cast<std::uint64_t>(tile.first_row + lesser(lane / mma_lanes_per_quad, tile.row_count - 1))
           * input_column_count.value);
    typename Shape::Accumulators segment_accumulators;
    ChunkInputWords inputs;
    ChunkInputWords next_inputs;

    set_to_zero(segment_accumulators);
    stage_chunk_of_every_segment<Shape>(tile_weight_rows, tile, input_column_count, segments, 0, staging.weights[0]);
    cudaGridDependencySynchronize();
    load_chunk_inputs<Shape>(inputs_of_row, first_lane_column, input_column_count, next_inputs);

    for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::uint32_t chunk_first_k_group = first_k_group + (chunk * Shape::k_groups_per_chunk);

#pragma unroll
        for (std::uint32_t chunk_group = 0; chunk_group < Shape::k_groups_per_chunk; ++chunk_group) {
            inputs[chunk_group] = next_inputs[chunk_group];
        }

        if (chunk + 1 < chunk_count) {
            stage_chunk_of_every_segment<Shape>(
                tile_weight_rows, tile, input_column_count, segments, chunk + 1, staging.weights[(chunk + 1) % 2]);
            load_chunk_inputs<Shape>(
                inputs_of_row,
                first_lane_column + ((chunk + 1) * Shape::chunk_input_columns),
                input_column_count,
                next_inputs);
        } else {
            __pipeline_commit();
        }

        __pipeline_wait_prior(1);
        __syncthreads();
        multiply_accumulate_staged_chunk<Shape>(
            staging.weights[chunk % 2],
            inputs,
            end_k_group > chunk_first_k_group ? end_k_group - chunk_first_k_group : 0,
            segment_accumulators);
        __syncthreads();
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

template <typename Shape, typename Store>
__device__ inline void project_row_grid_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    typename Shape::Accumulators running_sum_of_segments;

    accumulate_row_grid_tile<Shape>(input_rows, weight_rows, input_column_count, tile, staging, running_sum_of_segments);
    store_row_grid_tile<Shape>(tile, output_column_count.value, running_sum_of_segments, store);
}

template <typename Shape, typename Store>
__device__ inline void project_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    if constexpr (Shape::kind == MmaTileKind::Short) {
        project_short_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, staging, store);
    } else if constexpr (Shape::kind == MmaTileKind::Tall) {
        project_tall_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, staging, store);
    } else {
        project_row_grid_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, staging, store);
    }
}

using Bf16MmaShortTileShape = MmaShortTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES>;
using Bf16MmaTallTileShape = MmaTallTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_TALL_TILE_ROW_FRAGMENTS,
    MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;
using Bf16MmaRowGridTileShape = MmaRowGridTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_ROW_GRID_TILE_CHUNK_BUFFERS>;
using Fp8E4m3MmaShortTileShape = MmaShortTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES>;
using Fp8E4m3MmaTallTileShape = MmaTallTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_TALL_TILE_ROW_FRAGMENTS,
    MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;
using Fp8E4m3MmaRowGridTileShape = MmaRowGridTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_ROW_GRID_TILE_CHUNK_BUFFERS>;

}

#endif
