#ifndef MIST_NVFP4_MMA_PROJECTION_TILE_CUH
#define MIST_NVFP4_MMA_PROJECTION_TILE_CUH

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_pipeline.h>
#include <vector_types.h>

#include <cute/arch/mma_sm120.hpp>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "nvfp4.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t nvfp4_k_group_input_columns = mma_k_group_row_bytes * nvfp4_elements_per_packed_byte;
constexpr std::uint32_t nvfp4_k_group_block_scale_bytes = nvfp4_k_group_input_columns / nvfp4_elements_per_block;
constexpr std::uint32_t nvfp4_lane_word_bytes = sizeof(std::uint32_t);
constexpr std::uint32_t nvfp4_bytes_before_upper_k_half = mma_k_group_row_bytes / 2;

static_assert(nvfp4_k_group_block_scale_bytes == sizeof(std::uint32_t));

using Nvfp4MmaInstruction = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
    cute::float_e2m1_t,
    cute::float_e2m1_t,
    float,
    cute::float_ue4m3_t,
    nvfp4_elements_per_block>;

struct Nvfp4RowOperands {
    const std::uint8_t* packed_codes;
    const std::uint8_t* block_scales;
};

struct Nvfp4WeightLaneRows {
    const std::uint8_t* packed_codes_of_output_column;
    const std::uint8_t* packed_codes_of_output_column_plus_8;
    const std::uint8_t* block_scales_of_scale_factor_output_column;
};

struct Nvfp4KGroupWeights {
    MmaLaneOperandWords weights_of_output_column;
    MmaLaneOperandWords weights_of_output_column_plus_8;
    std::uint32_t block_scales;
};

struct Nvfp4KGroupInputs {
    MmaLaneOperandWords words;
    std::uint32_t block_scales;
};

template <std::uint32_t RowFragments>
struct Nvfp4TallTileLaneLayout {
    Nvfp4WeightLaneRows weights;
    Nvfp4RowOperands inputs_of_row_fragments[RowFragments];
    std::uint32_t in_bounds_row_fragment_count;
};

template <std::uint32_t RowFragments, std::uint32_t KGroupsPerRegisterBatch>
struct Nvfp4MmaTallTileShapeOf {
    static constexpr std::uint32_t k_group_input_columns = nvfp4_k_group_input_columns;
    static constexpr std::uint32_t row_fragments = RowFragments;
    static constexpr std::uint32_t rows = RowFragments * mma_activation_rows_per_fragment;
    static constexpr std::uint32_t columns = mma_output_columns_per_warp;
    static constexpr std::uint32_t threads = mma_chain_segment_count * threads_per_warp;
    static constexpr std::uint32_t k_groups_per_register_batch = KGroupsPerRegisterBatch;

    using Accumulators = float[RowFragments][mma_fragment_accumulators_per_lane];

    struct KGroupOperands {
        Nvfp4KGroupWeights weights;
        Nvfp4KGroupInputs inputs_of_row_fragments[RowFragments];
    };

    struct Staging {
        float segment_sums[mma_chain_segment_count][RowFragments][threads_per_warp][mma_fragment_accumulators_per_lane];
    };
};

template <std::uint32_t ChunkInputColumnBytes>
struct Nvfp4MmaShortTileShapeOf {
    static constexpr std::uint32_t k_group_input_columns = nvfp4_k_group_input_columns;
    static constexpr std::uint32_t k_groups_per_chunk = ChunkInputColumnBytes / mma_k_group_row_bytes;
    static constexpr std::uint32_t chunk_row_block_scale_bytes = k_groups_per_chunk * nvfp4_k_group_block_scale_bytes;
    static constexpr std::uint32_t chunk_input_column_vectors = ChunkInputColumnBytes / sizeof(uint4);
    static constexpr std::uint32_t staged_row_stride_bytes = ChunkInputColumnBytes + sizeof(uint4);
    /// A short tile holds one 8-row fragment (commit `420901c`; TODO.md, "short (≤ 8 rows; one warp per segment").
    static constexpr std::uint32_t row_fragments = 1;
    static constexpr std::uint32_t rows = mma_activation_rows_per_fragment;
    static constexpr std::uint32_t columns = mma_output_columns_per_warp;
    static constexpr std::uint32_t threads = mma_chain_segment_count * threads_per_warp;

    static_assert(ChunkInputColumnBytes % mma_k_group_row_bytes == 0);

    using Accumulators = float[1][mma_fragment_accumulators_per_lane];
    using ChunkInputs = Nvfp4KGroupInputs[k_groups_per_chunk];
    using StagedChunkWeights = std::uint8_t[mma_chain_segment_count][columns][staged_row_stride_bytes];
    using StagedChunkWeightBlockScales = std::uint8_t[mma_chain_segment_count][columns][chunk_row_block_scale_bytes];

    struct Staging {
        StagedChunkWeights weights[2];
        StagedChunkWeightBlockScales weight_block_scales[2];
        float segment_sums[mma_chain_segment_count][1][threads_per_warp][mma_fragment_accumulators_per_lane];
    };
};

__device__ inline std::uint32_t nvfp4_lane_word(const std::uint8_t* const bytes)
{
    std::uint32_t word = 0;

    std::memcpy(&word, __builtin_assume_aligned(bytes, nvfp4_lane_word_bytes), nvfp4_lane_word_bytes);

    return word;
}

__device__ inline MmaLaneOperandWords nvfp4_lane_operand_words(const std::uint8_t* const k_group_row_bytes)
{
    const std::size_t lane_in_quad = threadIdx.x % mma_lanes_per_quad;

    return MmaLaneOperandWords {
        nvfp4_lane_word(k_group_row_bytes + (lane_in_quad * nvfp4_lane_word_bytes)),
        nvfp4_lane_word(k_group_row_bytes + nvfp4_bytes_before_upper_k_half + (lane_in_quad * nvfp4_lane_word_bytes)),
    };
}

__device__ inline void multiply_accumulate_nvfp4_k_group(
    const Nvfp4KGroupWeights& weights,
    const Nvfp4KGroupInputs& inputs,
    float (&fragment_accumulators)[mma_fragment_accumulators_per_lane])
{
    Nvfp4MmaInstruction::fma(
        fragment_accumulators[0],
        fragment_accumulators[1],
        fragment_accumulators[2],
        fragment_accumulators[3],
        weights.weights_of_output_column.lower_k_half_word,
        weights.weights_of_output_column_plus_8.lower_k_half_word,
        weights.weights_of_output_column.upper_k_half_word,
        weights.weights_of_output_column_plus_8.upper_k_half_word,
        inputs.words.lower_k_half_word,
        inputs.words.upper_k_half_word,
        fragment_accumulators[0],
        fragment_accumulators[1],
        fragment_accumulators[2],
        fragment_accumulators[3],
        weights.block_scales,
        inputs.block_scales);
}

__device__ inline std::uint32_t lane_scale_factor_output_column_in_tile()
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;

    return (lane / mma_lanes_per_quad) + (mma_quads_per_warp * ((lane % mma_lanes_per_quad) % 2));
}

__device__ inline Nvfp4WeightLaneRows nvfp4_weight_lane_rows(
    const PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint64_t packed_row_bytes = input_column_count.value / nvfp4_elements_per_packed_byte;
    const std::uint64_t block_scale_row_bytes = input_column_count.value / nvfp4_elements_per_block;
    const std::uint32_t scale_factor_output_column = lane_scale_factor_output_column_in_tile();

    return Nvfp4WeightLaneRows {
        packed_weight_rows.elements
            + (static_cast<std::uint64_t>(tile.first_column + lesser(quad, tile.column_count - 1)) * packed_row_bytes),
        packed_weight_rows.elements
            + (static_cast<std::uint64_t>(tile.first_column + lesser(quad + mma_quads_per_warp, tile.column_count - 1))
               * packed_row_bytes),
        weight_block_scale_rows.elements
            + (static_cast<std::uint64_t>(tile.first_column + lesser(scale_factor_output_column, tile.column_count - 1))
               * block_scale_row_bytes),
    };
}

__device__ inline Nvfp4RowOperands nvfp4_row_operands(
    const Nvfp4RowOperands token_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile,
    const std::uint32_t row_fragment)
{
    const std::uint32_t quad = (threadIdx.x % threads_per_warp) / mma_lanes_per_quad;
    const std::uint64_t row =
        tile.first_row + lesser((row_fragment * mma_activation_rows_per_fragment) + quad, tile.row_count - 1);

    return Nvfp4RowOperands {
        token_rows.packed_codes + (row * (input_column_count.value / nvfp4_elements_per_packed_byte)),
        token_rows.block_scales + (row * (input_column_count.value / nvfp4_elements_per_block)),
    };
}

__device__ inline Nvfp4RowOperands nvfp4_weight_rows_from(
    const PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const InputColumnCount input_column_count,
    const std::uint64_t first_weight_row)
{
    return Nvfp4RowOperands {
        packed_weight_rows.elements + (first_weight_row * (input_column_count.value / nvfp4_elements_per_packed_byte)),
        weight_block_scale_rows.elements + (first_weight_row * (input_column_count.value / nvfp4_elements_per_block)),
    };
}

__device__ inline Nvfp4KGroupWeights loaded_nvfp4_k_group_weights(
    const Nvfp4WeightLaneRows& lane_rows,
    const std::uint32_t k_group)
{
    return Nvfp4KGroupWeights {
        nvfp4_lane_operand_words(lane_rows.packed_codes_of_output_column + (static_cast<std::size_t>(k_group) * mma_k_group_row_bytes)),
        nvfp4_lane_operand_words(lane_rows.packed_codes_of_output_column_plus_8 + (static_cast<std::size_t>(k_group) * mma_k_group_row_bytes)),
        nvfp4_lane_word(lane_rows.block_scales_of_scale_factor_output_column + (static_cast<std::size_t>(k_group) * nvfp4_k_group_block_scale_bytes)),
    };
}

__device__ inline Nvfp4KGroupInputs loaded_nvfp4_k_group_inputs(
    const Nvfp4RowOperands& row_operands,
    const std::uint32_t k_group)
{
    return Nvfp4KGroupInputs {
        nvfp4_lane_operand_words(row_operands.packed_codes + (static_cast<std::size_t>(k_group) * mma_k_group_row_bytes)),
        nvfp4_lane_word(row_operands.block_scales + (static_cast<std::size_t>(k_group) * nvfp4_k_group_block_scale_bytes)),
    };
}

template <typename Shape>
__device__ inline void multiply_accumulate_nvfp4_k_group_batch(
    const typename Shape::KGroupOperands (&operands)[Shape::k_groups_per_register_batch],
    const std::uint32_t batch_k_groups_in_segment,
    const std::uint32_t in_bounds_row_fragment_count,
    typename Shape::Accumulators& segment_accumulators)
{
#pragma unroll
    for (std::uint32_t batch_k_group = 0; batch_k_group < Shape::k_groups_per_register_batch; ++batch_k_group) {
#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
            if (batch_k_group < batch_k_groups_in_segment && row_fragment < in_bounds_row_fragment_count) {
                multiply_accumulate_nvfp4_k_group(
                    operands[batch_k_group].weights,
                    operands[batch_k_group].inputs_of_row_fragments[row_fragment],
                    segment_accumulators[row_fragment]);
            }
        }
    }
}

template <typename Shape>
__device__ inline void load_nvfp4_k_group_operands(
    const Nvfp4TallTileLaneLayout<Shape::row_fragments>& lane_layout,
    const std::uint32_t k_group,
    typename Shape::KGroupOperands& operands)
{
    operands.weights = loaded_nvfp4_k_group_weights(lane_layout.weights, k_group);

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        if (row_fragment < lane_layout.in_bounds_row_fragment_count) {
            operands.inputs_of_row_fragments[row_fragment] =
                loaded_nvfp4_k_group_inputs(lane_layout.inputs_of_row_fragments[row_fragment], k_group);
        }
    }
}

template <typename Shape, typename Store>
__device__ inline void project_nvfp4_tall_mma_tile(
    const Nvfp4RowOperands token_rows,
    const PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    using KGroupOperands = typename Shape::KGroupOperands;

    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    Nvfp4TallTileLaneLayout<Shape::row_fragments> lane_layout {
        nvfp4_weight_lane_rows(packed_weight_rows, weight_block_scale_rows, input_column_count, tile),
        {},
        (tile.row_count + mma_activation_rows_per_fragment - 1) / mma_activation_rows_per_fragment,
    };
    typename Shape::Accumulators segment_accumulators;
    KGroupOperands next_operands[Shape::k_groups_per_register_batch];

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        lane_layout.inputs_of_row_fragments[row_fragment] =
            nvfp4_row_operands(token_rows, input_column_count, tile, row_fragment);
    }

    set_to_zero(segment_accumulators);
    cudaGridDependencySynchronize();

#pragma unroll
    for (std::uint32_t batch_k_group = 0; batch_k_group < Shape::k_groups_per_register_batch; ++batch_k_group) {
        if (first_k_group + batch_k_group < end_k_group) {
            load_nvfp4_k_group_operands<Shape>(lane_layout, first_k_group + batch_k_group, next_operands[batch_k_group]);
        }
    }

    for (std::uint32_t batch_first_k_group = first_k_group; batch_first_k_group < end_k_group;
         batch_first_k_group += Shape::k_groups_per_register_batch) {
        KGroupOperands operands[Shape::k_groups_per_register_batch];
        const std::uint32_t next_batch_first_k_group = batch_first_k_group + Shape::k_groups_per_register_batch;

#pragma unroll
        for (std::uint32_t batch_k_group = 0; batch_k_group < Shape::k_groups_per_register_batch; ++batch_k_group) {
            operands[batch_k_group] = next_operands[batch_k_group];

            if (next_batch_first_k_group + batch_k_group < end_k_group) {
                load_nvfp4_k_group_operands<Shape>(
                    lane_layout, next_batch_first_k_group + batch_k_group, next_operands[batch_k_group]);
            }
        }

        multiply_accumulate_nvfp4_k_group_batch<Shape>(
            operands, end_k_group - batch_first_k_group, lane_layout.in_bounds_row_fragment_count, segment_accumulators);
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

template <typename Shape>
__device__ inline void stage_nvfp4_chunk_of_warp_segment(
    const Nvfp4RowOperands tile_weight_rows,
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    const std::uint32_t chunk_in_segment,
    typename Shape::Staging& staging,
    const std::uint32_t buffer)
{
    constexpr std::uint32_t row_vectors = Shape::chunk_input_column_vectors + Shape::k_groups_per_chunk;
    constexpr std::uint32_t staged_vector_count = Shape::columns * row_vectors;
    const std::uint32_t packed_row_bytes = input_column_count.value / nvfp4_elements_per_packed_byte;
    const std::uint32_t block_scale_row_bytes = input_column_count.value / nvfp4_elements_per_block;
    const std::uint32_t staged_segment = threadIdx.x / threads_per_warp;

    for (std::uint32_t vector_index = threadIdx.x % threads_per_warp; vector_index < staged_vector_count;
         vector_index += threads_per_warp) {
        const std::uint32_t row = vector_index / row_vectors;
        const std::uint32_t row_vector = vector_index % row_vectors;
        const std::uint32_t segment_first_k_group = staged_segment * segments.k_groups_per_segment;
        const std::uint32_t segment_end_k_group =
            lesser(segment_first_k_group + segments.k_groups_per_segment, segments.k_group_count);
        const std::uint32_t chunk_first_k_group = segment_first_k_group + (chunk_in_segment * Shape::k_groups_per_chunk);
        const bool row_holds_data = row < tile.column_count;

        if (row_vector < Shape::chunk_input_column_vectors) {
            const std::uint32_t chunk_byte = row_vector * sizeof(uint4);
            const std::uint32_t row_byte = (chunk_first_k_group * mma_k_group_row_bytes) + chunk_byte;
            const bool holds_data = row_holds_data && row_byte < segment_end_k_group * mma_k_group_row_bytes;

            __pipeline_memcpy_async(
                &staging.weights[buffer][staged_segment][row][chunk_byte],
                holds_data ? tile_weight_rows.packed_codes
                        + ((static_cast<std::uint64_t>(row) * packed_row_bytes) + row_byte)
                           : tile_weight_rows.packed_codes,
                sizeof(uint4),
                holds_data ? 0 : sizeof(uint4));
        } else {
            const std::uint32_t chunk_k_group = row_vector - Shape::chunk_input_column_vectors;
            const std::uint32_t chunk_byte = chunk_k_group * nvfp4_k_group_block_scale_bytes;
            const bool holds_data = row_holds_data && chunk_first_k_group + chunk_k_group < segment_end_k_group;

            __pipeline_memcpy_async(
                &staging.weight_block_scales[buffer][staged_segment][row][chunk_byte],
                holds_data ? tile_weight_rows.block_scales
                        + ((static_cast<std::uint64_t>(row) * block_scale_row_bytes)
                           + (static_cast<std::uint64_t>(chunk_first_k_group + chunk_k_group) * nvfp4_k_group_block_scale_bytes))
                           : tile_weight_rows.block_scales,
                nvfp4_k_group_block_scale_bytes,
                holds_data ? 0 : nvfp4_k_group_block_scale_bytes);
        }
    }

    __pipeline_commit();
}

template <typename Shape>
__device__ inline void load_nvfp4_chunk_inputs(
    const Nvfp4RowOperands& row_operands,
    const std::uint32_t chunk_first_k_group,
    const std::uint32_t end_k_group,
    typename Shape::ChunkInputs& inputs)
{
#pragma unroll
    for (std::uint32_t chunk_k_group = 0; chunk_k_group < Shape::k_groups_per_chunk; ++chunk_k_group) {
        inputs[chunk_k_group] = chunk_first_k_group + chunk_k_group < end_k_group
            ? loaded_nvfp4_k_group_inputs(row_operands, chunk_first_k_group + chunk_k_group)
            : Nvfp4KGroupInputs {};
    }
}

template <typename Shape>
__device__ inline void multiply_accumulate_nvfp4_staged_chunk(
    const typename Shape::Staging& staging,
    const std::uint32_t buffer,
    const typename Shape::ChunkInputs& inputs,
    const std::uint32_t segment_k_groups_from_chunk_start,
    typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t segment = threadIdx.x / threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t scale_factor_output_column = lane_scale_factor_output_column_in_tile();

#pragma unroll
    for (std::uint32_t chunk_k_group = 0; chunk_k_group < Shape::k_groups_per_chunk; ++chunk_k_group) {
        if (chunk_k_group < segment_k_groups_from_chunk_start) {
            const std::uint32_t k_group_byte = chunk_k_group * mma_k_group_row_bytes;

            multiply_accumulate_nvfp4_k_group(
                Nvfp4KGroupWeights {
                    nvfp4_lane_operand_words(&staging.weights[buffer][segment][quad][k_group_byte]),
                    nvfp4_lane_operand_words(
                        &staging.weights[buffer][segment][quad + mma_quads_per_warp][k_group_byte]),
                    nvfp4_lane_word(&staging.weight_block_scales[buffer][segment][scale_factor_output_column]
                                                                [chunk_k_group * nvfp4_k_group_block_scale_bytes]),
                },
                inputs[chunk_k_group],
                segment_accumulators[0]);
        }
    }
}

template <typename Shape, typename Store>
__device__ inline void project_nvfp4_short_mma_tile(
    const Nvfp4RowOperands token_rows,
    const PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    using ChunkInputs = typename Shape::ChunkInputs;

    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const Nvfp4RowOperands row_operands = nvfp4_row_operands(token_rows, input_column_count, tile, 0);
    const Nvfp4RowOperands tile_weight_rows =
        nvfp4_weight_rows_from(packed_weight_rows, weight_block_scale_rows, input_column_count, tile.first_column);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const std::uint32_t chunk_count =
        (segments.k_groups_per_segment + Shape::k_groups_per_chunk - 1) / Shape::k_groups_per_chunk;
    typename Shape::Accumulators segment_accumulators;
    ChunkInputs inputs;
    ChunkInputs next_inputs;

    set_to_zero(segment_accumulators);
    stage_nvfp4_chunk_of_warp_segment<Shape>(tile_weight_rows, tile, input_column_count, segments, 0, staging, 0);
    cudaGridDependencySynchronize();
    load_nvfp4_chunk_inputs<Shape>(row_operands, first_k_group, end_k_group, next_inputs);

    for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::uint32_t chunk_first_k_group = first_k_group + (chunk * Shape::k_groups_per_chunk);

#pragma unroll
        for (std::uint32_t chunk_k_group = 0; chunk_k_group < Shape::k_groups_per_chunk; ++chunk_k_group) {
            inputs[chunk_k_group] = next_inputs[chunk_k_group];
        }

        if (chunk + 1 < chunk_count) {
            stage_nvfp4_chunk_of_warp_segment<Shape>(
                tile_weight_rows, tile, input_column_count, segments, chunk + 1, staging, (chunk + 1) % 2);
            load_nvfp4_chunk_inputs<Shape>(
                row_operands, chunk_first_k_group + Shape::k_groups_per_chunk, end_k_group, next_inputs);
        } else {
            __pipeline_commit();
        }

        __pipeline_wait_prior(1);
        __syncwarp();
        multiply_accumulate_nvfp4_staged_chunk<Shape>(
            staging,
            chunk % 2,
            inputs,
            end_k_group > chunk_first_k_group ? end_k_group - chunk_first_k_group : 0,
            segment_accumulators);
        __syncwarp();
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

template <
    std::uint32_t RowFragmentsPerWarp,
    std::uint32_t ColumnFragmentsPerWarp,
    std::uint32_t WarpsAlongRows,
    std::uint32_t WarpsAlongOutputColumns,
    std::uint32_t ChunkRowPackedBytes,
    std::uint32_t ChunkBuffers,
    std::uint32_t StagingThreads>
struct Nvfp4MmaRowGridTileShapeOf {
    static constexpr std::uint32_t k_group_input_columns = nvfp4_k_group_input_columns;
    static constexpr std::uint32_t k_groups_per_chunk = ChunkRowPackedBytes / mma_k_group_row_bytes;
    static constexpr std::uint32_t chunk_input_columns = k_groups_per_chunk * nvfp4_k_group_input_columns;
    static constexpr std::uint32_t chunk_row_block_scale_bytes = k_groups_per_chunk * nvfp4_k_group_block_scale_bytes;
    static constexpr std::uint32_t row_fragments = RowFragmentsPerWarp;
    static constexpr std::uint32_t rows_per_warp = RowFragmentsPerWarp * mma_activation_rows_per_fragment;
    static constexpr std::uint32_t rows = rows_per_warp * WarpsAlongRows;
    static constexpr std::uint32_t warps_along_output_columns = WarpsAlongOutputColumns;
    static constexpr std::uint32_t column_fragments_per_warp = ColumnFragmentsPerWarp;
    static constexpr std::uint32_t columns_per_warp = ColumnFragmentsPerWarp * mma_output_columns_per_warp;
    static constexpr std::uint32_t columns = WarpsAlongOutputColumns * columns_per_warp;
    static constexpr std::uint32_t chunk_buffer_count = ChunkBuffers;
    static constexpr std::uint32_t mma_warps = WarpsAlongOutputColumns * WarpsAlongRows;
    static constexpr std::uint32_t mma_threads = mma_warps * threads_per_warp;
    static constexpr std::uint32_t threads = mma_threads + StagingThreads;
    static constexpr std::uint32_t staged_row_stride_vectors = ChunkRowPackedBytes / sizeof(cute::uint128_t);

    static_assert(staged_row_stride_vectors == RowXorSwizzledVectorPlacement::vectors_per_row);

    static_assert(ChunkRowPackedBytes % mma_k_group_row_bytes == 0);
    static_assert(RowFragmentsPerWarp % 2 == 0);

    using Accumulators = float[ColumnFragmentsPerWarp * RowFragmentsPerWarp][mma_fragment_accumulators_per_lane];

    struct ChunkStaging {
        cute::uint128_t inputs[rows][staged_row_stride_vectors];
        cute::uint128_t weights[columns][staged_row_stride_vectors];
        std::uint8_t input_block_scales[rows][chunk_row_block_scale_bytes] {};
        std::uint8_t weight_block_scales[columns][chunk_row_block_scale_bytes] {};
    };

    struct Staging {
        ChunkStaging chunk_buffers[ChunkBuffers];
        std::uint64_t buffer_filled_barriers[ChunkBuffers] {};
        std::uint64_t buffer_released_barriers[ChunkBuffers] {};
    };
};

template <std::uint32_t Threads, typename BlockScaleRowAddressOf, std::uint32_t RowCapacity, std::uint32_t ChunkRowBlockScaleBytes>
__device__ inline void stage_block_scale_rows_of_chunk_from_gathered_rows(
    const BlockScaleRowAddressOf block_scale_row_address_of,
    const RowCount row_count,
    const InputColumnCount input_column_count,
    const std::uint32_t chunk_first_k_group,
    std::uint8_t (&staged)[RowCapacity][ChunkRowBlockScaleBytes],
    const std::uint32_t copying_thread_index)
{
    constexpr std::uint32_t k_groups_per_chunk = ChunkRowBlockScaleBytes / nvfp4_k_group_block_scale_bytes;
    const std::uint32_t k_group_count = input_column_count.value / nvfp4_k_group_input_columns;
    const std::uint32_t staged_row_count = lesser(RowCapacity, row_count.value);

    static_assert(ChunkRowBlockScaleBytes == sizeof(uint4));

    if ((input_column_count.value / nvfp4_elements_per_block) % ChunkRowBlockScaleBytes == 0) {
        for (std::uint32_t row = copying_thread_index; row < staged_row_count; row += Threads) {
            __pipeline_memcpy_async(
                &staged[row][0],
                block_scale_row_address_of(row) + (static_cast<std::uint64_t>(chunk_first_k_group) * nvfp4_k_group_block_scale_bytes),
                ChunkRowBlockScaleBytes);
        }

        return;
    }

    for (std::uint32_t word_index = copying_thread_index; word_index < staged_row_count * k_groups_per_chunk; word_index += Threads) {
        const std::uint32_t row = word_index / k_groups_per_chunk;
        const std::uint32_t chunk_k_group = word_index % k_groups_per_chunk;
        const std::uint32_t k_group = chunk_first_k_group + chunk_k_group;
        const bool holds_data = k_group < k_group_count;
        const std::uint8_t* const row_block_scales = block_scale_row_address_of(row);

        __pipeline_memcpy_async(
            &staged[row][chunk_k_group * nvfp4_k_group_block_scale_bytes],
            holds_data ? row_block_scales + (static_cast<std::uint64_t>(k_group) * nvfp4_k_group_block_scale_bytes)
                       : row_block_scales,
            nvfp4_k_group_block_scale_bytes,
            holds_data ? 0 : nvfp4_k_group_block_scale_bytes);
    }
}

template <std::uint32_t Threads, std::uint32_t RowCapacity, std::uint32_t ChunkRowBlockScaleBytes>
__device__ inline void stage_block_scale_rows_of_chunk(
    const std::uint8_t* const block_scale_rows,
    const RowCount row_count,
    const InputColumnCount input_column_count,
    const std::uint32_t chunk_first_k_group,
    std::uint8_t (&staged)[RowCapacity][ChunkRowBlockScaleBytes],
    const std::uint32_t copying_thread_index)
{
    const std::uint64_t block_scale_row_bytes = input_column_count.value / nvfp4_elements_per_block;

    stage_block_scale_rows_of_chunk_from_gathered_rows<Threads>(
        [block_scale_rows, block_scale_row_bytes](const std::uint32_t row) {
            return block_scale_rows + (static_cast<std::uint64_t>(row) * block_scale_row_bytes);
        },
        row_count,
        input_column_count,
        chunk_first_k_group,
        staged,
        copying_thread_index);
}

template <typename Shape, bool TileFillsRowCapacity>
__device__ inline void accumulate_nvfp4_row_grid_k_group(
    const typename Shape::ChunkStaging& staging,
    const RowGridWarpKGroupPosition position,
    const RowCount held_row_count,
    typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t quad = (threadIdx.x % threads_per_warp) / mma_lanes_per_quad;
    const std::uint32_t block_scale_offset = position.k_group_in_chunk * nvfp4_k_group_block_scale_bytes;
    MmaRowFragmentPairInputs inputs_of_row_fragment_pairs[Shape::row_fragments / 2] {};
    std::uint32_t input_block_scales_of_row_fragments[Shape::row_fragments] {};

#pragma unroll
    for (std::uint32_t row_fragment_pair = 0; row_fragment_pair < Shape::row_fragments / 2; ++row_fragment_pair) {
        inputs_of_row_fragment_pairs[row_fragment_pair] = loaded_row_fragment_pair_inputs<Shape>(staging, position, row_fragment_pair);
    }

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        input_block_scales_of_row_fragments[row_fragment] = nvfp4_lane_word(
            &staging.input_block_scales[position.warp_first_input_row_in_tile + (row_fragment * mma_activation_rows_per_fragment) + quad]
                                       [block_scale_offset]);
    }

#pragma unroll
    for (std::uint32_t column_fragment = 0; column_fragment < Shape::column_fragments_per_warp; ++column_fragment) {
        const MmaColumnFragmentWeights weights = loaded_column_fragment_weights<Shape>(staging, position, column_fragment);
        const std::uint32_t weight_block_scales = nvfp4_lane_word(
            &staging.weight_block_scales[position.warp_first_output_column_in_tile + (column_fragment * mma_output_columns_per_warp) +
                                         lane_scale_factor_output_column_in_tile()][block_scale_offset]);

#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
            if (row_fragment_has_any_held_row<TileFillsRowCapacity>(
                    position.warp_first_input_row_in_tile + (row_fragment * mma_activation_rows_per_fragment), held_row_count)) {
                const MmaRowFragmentPairInputs& pair_inputs = inputs_of_row_fragment_pairs[row_fragment / 2];

                multiply_accumulate_nvfp4_k_group(
                    Nvfp4KGroupWeights {weights.of_output_column, weights.of_output_column_plus_8, weight_block_scales},
                    Nvfp4KGroupInputs {
                        row_fragment % 2 == 0 ? pair_inputs.of_first_fragment : pair_inputs.of_second_fragment,
                        input_block_scales_of_row_fragments[row_fragment],
                    },
                    segment_accumulators[(column_fragment * Shape::row_fragments) + row_fragment]);
            }
        }
    }
}

template <typename Shape, typename InputRowOperands, typename Store>
__device__ inline void project_nvfp4_row_grid_tile_of_gathered_input_rows(
    const ProjectionTile tile,
    const InputRowOperands input_row_operands_of,
    const Nvfp4RowOperands tile_weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    typename Shape::Staging& staging,
    const Store store)
{
    const MmaChainSegmentation segments = mma_chain_segmentation_of<nvfp4_k_group_input_columns>(input_column_count);
    const InputColumnCount packed_row_bytes {input_column_count.value / nvfp4_elements_per_packed_byte};
    typename Shape::Accumulators running_sum_of_segments;

    stage_and_accumulate_row_grid_chunks<Shape>(
        tile,
        input_column_count,
        segments,
        staging,
        [&](const RowGridChunkCopy chunk_copy) {
            stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::k_groups_per_chunk * mma_k_group_row_bytes, RowXorSwizzledVectorPlacement>(
                tile_weight_rows.packed_codes,
                RowCount {tile.column_count},
                packed_row_bytes,
                chunk_copy.chunk_first_input_column / nvfp4_elements_per_packed_byte,
                staging.chunk_buffers[chunk_copy.buffer_index].weights,
                chunk_copy.copying_thread_index);
            stage_block_scale_rows_of_chunk<row_grid_tile_staging_threads>(
                tile_weight_rows.block_scales,
                RowCount {tile.column_count},
                input_column_count,
                chunk_copy.chunk_first_input_column / nvfp4_k_group_input_columns,
                staging.chunk_buffers[chunk_copy.buffer_index].weight_block_scales,
                chunk_copy.copying_thread_index);
        },
        [&](const RowGridChunkCopy chunk_copy) {
            stage_rows_of_chunk_from_gathered_rows<row_grid_tile_staging_threads, Shape::k_groups_per_chunk * mma_k_group_row_bytes, RowXorSwizzledVectorPlacement>(
                [&](const std::uint32_t tile_row) { return input_row_operands_of(tile_row).packed_codes; },
                RowCount {tile.row_count},
                packed_row_bytes,
                chunk_copy.chunk_first_input_column / nvfp4_elements_per_packed_byte,
                staging.chunk_buffers[chunk_copy.buffer_index].inputs,
                chunk_copy.copying_thread_index);
            stage_block_scale_rows_of_chunk_from_gathered_rows<row_grid_tile_staging_threads>(
                [&](const std::uint32_t tile_row) { return input_row_operands_of(tile_row).block_scales; },
                RowCount {tile.row_count},
                input_column_count,
                chunk_copy.chunk_first_input_column / nvfp4_k_group_input_columns,
                staging.chunk_buffers[chunk_copy.buffer_index].input_block_scales,
                chunk_copy.copying_thread_index);
        },
        running_sum_of_segments,
        [&](const std::uint32_t buffer_index,
            const RowGridWarpKGroupPosition position,
            const auto tile_fills_row_capacity,
            typename Shape::Accumulators& segment_accumulators) {
            accumulate_nvfp4_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                staging.chunk_buffers[buffer_index], position, RowCount {tile.row_count}, segment_accumulators);
        });

    if (!thread_is_in_row_grid_staging_warp<Shape>()) {
        store_row_grid_tile<Shape>(tile, output_column_count.value, running_sum_of_segments, store);
    }
}

template <typename Shape, typename Store>
__device__ inline void project_nvfp4_row_grid_mma_tile(
    const Nvfp4RowOperands input_rows,
    const PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const std::uint64_t packed_row_bytes = input_column_count.value / nvfp4_elements_per_packed_byte;
    const std::uint64_t block_scale_row_bytes = input_column_count.value / nvfp4_elements_per_block;

    project_nvfp4_row_grid_tile_of_gathered_input_rows<Shape>(
        tile,
        [&](const std::uint32_t tile_row) {
            const std::uint64_t row = static_cast<std::uint64_t>(tile.first_row) + tile_row;

            return Nvfp4RowOperands {
                input_rows.packed_codes + (row * packed_row_bytes), input_rows.block_scales + (row * block_scale_row_bytes)};
        },
        nvfp4_weight_rows_from(packed_weight_rows, weight_block_scale_rows, input_column_count, tile.first_column),
        input_column_count,
        output_column_count,
        staging,
        store);
}

struct Nvfp4InputTensorMaps {
    CUtensorMap packed_codes;
    CUtensorMap block_scales;
};

struct Nvfp4WeightTensorMaps {
    CUtensorMap packed_codes;
    CUtensorMap block_scales;
};

struct ChunkRowsOrigin {
    std::uint32_t chunk;
    std::uint32_t first_row;
};

template <typename Shape, typename OperandTensorMaps>
__device__ inline void copy_nvfp4_chunk_rows(
    const OperandTensorMaps& tensor_maps,
    cute::uint128_t (&packed_codes)[Shape::rows][Shape::staged_row_stride_vectors],
    std::uint8_t (&block_scales)[Shape::rows][Shape::chunk_row_block_scale_bytes],
    std::uint64_t* const filled_barrier,
    const ChunkRowsOrigin origin)
{
    constexpr std::uint32_t chunk_row_packed_bytes = Shape::staged_row_stride_vectors * static_cast<std::uint32_t>(sizeof(cute::uint128_t));

    copy_tensor_map_box_to_shared(
        &packed_codes[0][0], tensor_maps.packed_codes, filled_barrier, TensorMapBoxOrigin {origin.chunk * chunk_row_packed_bytes, origin.first_row});
    copy_tensor_map_box_to_shared(
        &block_scales[0][0],
        tensor_maps.block_scales,
        filled_barrier,
        TensorMapBoxOrigin {origin.chunk * Shape::chunk_row_block_scale_bytes, origin.first_row});
}

template <typename Shape>
__device__ inline void copy_nvfp4_chunk_weights(
    const Nvfp4WeightTensorMaps& weight_maps,
    typename Shape::Staging& staging,
    const ProjectionTile tile,
    const std::uint32_t chunk)
{
    const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

    copy_nvfp4_chunk_rows<Shape>(
        weight_maps,
        staging.chunk_buffers[buffer_index].weights,
        staging.chunk_buffers[buffer_index].weight_block_scales,
        &staging.buffer_filled_barriers[buffer_index],
        ChunkRowsOrigin {chunk, tile.first_column});
}

template <typename Shape>
__device__ inline void copy_nvfp4_chunk_inputs(
    const Nvfp4InputTensorMaps& input_maps,
    typename Shape::Staging& staging,
    const ProjectionTile tile,
    const std::uint32_t chunk)
{
    const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

    copy_nvfp4_chunk_rows<Shape>(
        input_maps,
        staging.chunk_buffers[buffer_index].inputs,
        staging.chunk_buffers[buffer_index].input_block_scales,
        &staging.buffer_filled_barriers[buffer_index],
        ChunkRowsOrigin {chunk, tile.first_row});
}

template <typename Shape, typename Store>
__device__ inline void project_nvfp4_mma_row_grid_tile_staged_by_tma(
    const Nvfp4InputTensorMaps& input_maps,
    const Nvfp4WeightTensorMaps& weight_maps,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const Store store)
{
    static_assert(Shape::rows == Shape::columns);
    static_assert(sizeof(typename Shape::ChunkStaging) % swizzled_shared_destination_alignment_bytes == 0);

    constexpr std::uint32_t chunk_bytes = (Shape::rows + Shape::columns) *
                                          ((Shape::staged_row_stride_vectors * static_cast<std::uint32_t>(sizeof(cute::uint128_t))) +
                                           Shape::chunk_row_block_scale_bytes);
    const ProjectionTile tile = mma_projection_tile_of_thread_block<Shape>(row_count.value, output_column_count.value);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<nvfp4_k_group_input_columns>(input_column_count);
    const std::uint32_t chunk_count = row_grid_input_column_chunk_count<Shape>(input_column_count);
    const std::uint32_t prefetched_chunk_count = lesser(Shape::chunk_buffer_count, chunk_count);
    const bool copies_chunks = threadIdx.x == 0;
    typename Shape::Accumulators segment_accumulators;
    typename Shape::Accumulators running_sum_of_segments;
    RowGridSegmentBoundary segment_boundary {segments.k_groups_per_segment};

    init_tma_staged_chunk_barriers<Shape>(staging);

    if (copies_chunks) {
        for (std::uint32_t chunk = 0; chunk < prefetched_chunk_count; ++chunk) {
            cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&staging.buffer_filled_barriers[chunk], chunk_bytes);
            copy_nvfp4_chunk_weights<Shape>(weight_maps, staging, tile, chunk);
        }
    }

    cudaGridDependencySynchronize();

    if (copies_chunks) {
        for (std::uint32_t chunk = 0; chunk < prefetched_chunk_count; ++chunk) {
            copy_nvfp4_chunk_inputs<Shape>(input_maps, staging, tile, chunk);
        }
    }

    set_to_zero(segment_accumulators);
    set_to_zero(running_sum_of_segments);

    const auto accumulate_chunks = [&](const auto tile_fills_row_capacity) {
        for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;
            const std::uint32_t buffer_phase = (chunk / Shape::chunk_buffer_count) % 2;

            cutlass::arch::ClusterBarrier::wait(&staging.buffer_filled_barriers[buffer_index], buffer_phase);
            accumulate_row_grid_chunk<Shape>(
                chunk * Shape::k_groups_per_chunk,
                segments,
                segment_boundary,
                segment_accumulators,
                running_sum_of_segments,
                [&](const std::uint32_t k_group_in_chunk) {
                    accumulate_nvfp4_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                        staging.chunk_buffers[buffer_index],
                        row_grid_warp_k_group_position<Shape>(k_group_in_chunk),
                        RowCount {tile.row_count},
                        segment_accumulators);
                });
            __syncwarp();

            if (threadIdx.x % threads_per_warp == 0) {
                cutlass::arch::ClusterBarrier::arrive(&staging.buffer_released_barriers[buffer_index]);
            }

            if (copies_chunks && chunk + Shape::chunk_buffer_count < chunk_count) {
                cutlass::arch::ClusterBarrier::wait(&staging.buffer_released_barriers[buffer_index], buffer_phase);
                cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&staging.buffer_filled_barriers[buffer_index], chunk_bytes);
                copy_nvfp4_chunk_weights<Shape>(weight_maps, staging, tile, chunk + Shape::chunk_buffer_count);
                copy_nvfp4_chunk_inputs<Shape>(input_maps, staging, tile, chunk + Shape::chunk_buffer_count);
            }
        }
    };

    if (tile.row_count == Shape::rows) {
        accumulate_chunks(std::true_type {});
    } else {
        accumulate_chunks(std::false_type {});
    }

    move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
    store_row_grid_tile<Shape>(tile, output_column_count.value, running_sum_of_segments, store);
}

using Nvfp4MmaShortTileShape = Nvfp4MmaShortTileShapeOf<MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES>;
using Nvfp4MmaTallTileShape =
    Nvfp4MmaTallTileShapeOf<MIST_MMA_TALL_TILE_ROW_FRAGMENTS, MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;
using Nvfp4MmaRowGridTileShape = Nvfp4MmaRowGridTileShapeOf<
    MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS,
    row_grid_tile_staging_threads>;
using Nvfp4MmaRowGridTileShapeStagedByTma = Nvfp4MmaRowGridTileShapeOf<
    MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_NVFP4_ROW_GRID_TILE_CHUNK_BUFFERS,
    0>;

}

#endif
