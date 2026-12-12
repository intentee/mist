#ifndef MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH
#define MIST_NVFP4_EXPERT_MMA_PROJECTION_TILE_CUH

#include <cstdint>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_pipeline.h>

#include <cutlass/arch/barrier.h>

#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mixture_of_experts.cuh"
#include "mma_projection_tile.cuh"
#include "nvfp4.cuh"
#include "nvfp4_mma_projection_tile.cuh"
#include "reductions.cuh"

namespace mist {

struct ExpertTiles {
    ExpertTileExperts<const std::uint32_t> experts;
    ExpertTileFirstRows<const std::uint32_t> first_rows;
    ExpertTileRowCounts<const std::uint32_t> row_counts;
    ExpertTileCount<const std::uint32_t> count;
};

struct Nvfp4ExpertWeightArrays {
    PackedWeightRows<const std::uint8_t> packed_rows;
    BlockScaleRows<const std::uint8_t> block_scale_rows;
    AccumulatorScale<const float> accumulator_scales;
    OutputColumnsPerAccumulatorScale output_columns_per_accumulator_scale;
};

struct Nvfp4ExpertAccumulatorScales {
    AccumulatorScale<const float> scales;
    OutputColumnsPerAccumulatorScale output_columns_per_scale;
};

constexpr std::uint32_t nvfp4_expert_tile_mma_warps = MIST_NVFP4_EXPERT_TILE_MMA_WARPS;
constexpr std::uint32_t nvfp4_expert_tma_staging_threads = threads_per_warp;

using Nvfp4ExpertTileShape = Nvfp4MmaRowGridTileShapeOf<
    nvfp4_expert_tile_row_fragments,
    1,
    1,
    nvfp4_expert_tile_mma_warps,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_NVFP4_EXPERT_TILE_CHUNK_BUFFERS,
    row_grid_tile_staging_threads>;

template <std::uint32_t StagingThreads>
struct Nvfp4ExpertTmaTileShapeOf {
    using Base = Nvfp4MmaRowGridTileShapeOf<
        nvfp4_expert_tile_row_fragments,
        1,
        1,
        nvfp4_expert_tile_mma_warps,
        MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
        MIST_NVFP4_EXPERT_TILE_CHUNK_BUFFERS,
        StagingThreads>;

    static constexpr std::uint32_t k_group_input_columns = Base::k_group_input_columns;
    static constexpr std::uint32_t k_groups_per_chunk = Base::k_groups_per_chunk;
    static constexpr std::uint32_t chunk_input_columns = Base::chunk_input_columns;
    static constexpr std::uint32_t chunk_row_block_scale_bytes = Base::chunk_row_block_scale_bytes;
    static constexpr std::uint32_t chunk_row_packed_bytes =
        Base::staged_row_stride_vectors * static_cast<std::uint32_t>(sizeof(cute::uint128_t));
    static constexpr std::uint32_t row_fragments = Base::row_fragments;
    static constexpr std::uint32_t rows_per_warp = Base::rows_per_warp;
    static constexpr std::uint32_t rows = Base::rows;
    static constexpr std::uint32_t warps_along_output_columns = Base::warps_along_output_columns;
    static constexpr std::uint32_t column_fragments_per_warp = Base::column_fragments_per_warp;
    static constexpr std::uint32_t columns_per_warp = Base::columns_per_warp;
    static constexpr std::uint32_t columns = Base::columns;
    static constexpr std::uint32_t chunk_buffer_count = Base::chunk_buffer_count;
    static constexpr std::uint32_t mma_warps = Base::mma_warps;
    static constexpr std::uint32_t mma_threads = Base::mma_threads;
    static constexpr std::uint32_t staging_threads = StagingThreads;
    static constexpr std::uint32_t threads = Base::threads;
    static constexpr std::uint32_t staged_row_stride_vectors = Base::staged_row_stride_vectors;
    static constexpr std::uint32_t weight_chunk_bytes = columns * (chunk_row_packed_bytes + chunk_row_block_scale_bytes);
    static constexpr std::uint32_t input_chunk_bytes = rows * (chunk_row_packed_bytes + chunk_row_block_scale_bytes);
    static constexpr std::uint32_t total_chunk_bytes = weight_chunk_bytes + input_chunk_bytes;

    using Accumulators = typename Base::Accumulators;

    struct alignas(swizzled_shared_destination_alignment_bytes) ChunkStaging {
        cute::uint128_t inputs[rows][staged_row_stride_vectors];
        cute::uint128_t weights[columns][staged_row_stride_vectors];
        std::uint8_t input_block_scales[rows][chunk_row_block_scale_bytes] {};
        std::uint8_t weight_block_scales[columns][chunk_row_block_scale_bytes] {};
    };

    static_assert(sizeof(ChunkStaging) % swizzled_shared_destination_alignment_bytes == 0U);

    struct Staging {
        ChunkStaging chunk_buffers[chunk_buffer_count];
        std::uint64_t buffer_filled_barriers[chunk_buffer_count] {};
        std::uint64_t buffer_released_barriers[chunk_buffer_count] {};
    };
};

using Nvfp4ExpertTmaGroupedTileShape = Nvfp4ExpertTmaTileShapeOf<nvfp4_expert_tma_staging_threads>;
using Nvfp4ExpertTmaGatheringTileShape = Nvfp4ExpertTmaTileShapeOf<row_grid_tile_staging_threads>;

template <typename Shape>
__device__ inline void invalidate_staged_chunk_barriers(typename Shape::Staging& staging)
{
    __syncthreads();

    if (threadIdx.x == 0U) {
#pragma unroll
        for (std::uint32_t buffer_index = 0U; buffer_index < Shape::chunk_buffer_count; ++buffer_index) {
            cutlass::arch::ClusterBarrier::invalidate(&staging.buffer_filled_barriers[buffer_index]);
            cutlass::arch::ClusterBarrier::invalidate(&staging.buffer_released_barriers[buffer_index]);
        }
    }

    __syncthreads();
}

__device__ inline Nvfp4RowOperands nvfp4_input_row_at(
    const Nvfp4RowOperands input_rows,
    const InputColumnCount input_column_count,
    const std::uint64_t row)
{
    return Nvfp4RowOperands {
        input_rows.packed_codes + (row * (input_column_count.value / nvfp4_elements_per_packed_byte)),
        input_rows.block_scales + (row * (input_column_count.value / nvfp4_elements_per_block)),
    };
}

template <typename InputRowOf>
__device__ inline void project_nvfp4_expert_mma_tile(
    const InputRowOf input_row_operands_of,
    const Nvfp4ExpertWeightArrays weights,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows,
    Nvfp4ExpertTileShape::Staging& staging)
{
    cudaGridDependencySynchronize();

    const std::uint32_t active_tile_count = *tiles.count.elements;
    const std::uint32_t col_tile_count =
        (output_column_count.value + Nvfp4ExpertTileShape::columns - 1U) / Nvfp4ExpertTileShape::columns;
    const std::uint32_t total_work = active_tile_count * col_tile_count;

    for (std::uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const std::uint32_t tile_idx = work / col_tile_count;
        const std::uint32_t col_tile = work % col_tile_count;
        const std::uint32_t first_column = col_tile * Nvfp4ExpertTileShape::columns;
        const std::uint32_t expert = tiles.experts.elements[tile_idx];
        const ProjectionTile tile {
            tiles.first_rows.elements[tile_idx],
            tiles.row_counts.elements[tile_idx],
            first_column,
            lesser(Nvfp4ExpertTileShape::columns, output_column_count.value - first_column),
        };
        const float* const expert_accumulator_scales = weights.accumulator_scales.elements
            + (static_cast<std::uint64_t>(expert)
               * (output_column_count.value / weights.output_columns_per_accumulator_scale.value));

        project_nvfp4_row_grid_tile_of_gathered_input_rows<Nvfp4ExpertTileShape>(
            tile,
            [&](const std::uint32_t tile_row) { return input_row_operands_of(tile.first_row + tile_row); },
            nvfp4_weight_rows_from(
                weights.packed_rows,
                weights.block_scale_rows,
                input_column_count,
                (static_cast<std::uint64_t>(expert) * output_column_count.value) + first_column),
            input_column_count,
            output_column_count,
            staging,
            ProjectionOutputStore {
                [expert_accumulator_scales, &weights](const ProjectionOutputElement element, const float sum) {
                    return __fmul_rn(
                        expert_accumulator_scales[element.output_column / weights.output_columns_per_accumulator_scale.value],
                        sum);
                },
                [output_rows](const ProjectionOutputElement element, const float value) {
                    output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
                },
            });
        invalidate_staged_chunk_barriers<Nvfp4ExpertTileShape>(staging);
    }
}

template <typename Shape>
__device__ inline void copy_nvfp4_expert_weight_chunk_tma(
    const Nvfp4WeightTensorMaps& weight_maps,
    typename Shape::Staging& staging,
    const ChunkRowsOrigin origin)
{
    const std::uint32_t buffer_index = origin.chunk % Shape::chunk_buffer_count;
    auto& chunk_buf = staging.chunk_buffers[buffer_index];
    std::uint64_t* const barrier = &staging.buffer_filled_barriers[buffer_index];

    copy_tensor_map_box_to_shared(
        &chunk_buf.weights[0][0],
        weight_maps.packed_codes,
        barrier,
        TensorMapBoxOrigin {origin.chunk * Shape::chunk_row_packed_bytes, origin.first_row});
    copy_tensor_map_box_to_shared(
        &chunk_buf.weight_block_scales[0][0],
        weight_maps.block_scales,
        barrier,
        TensorMapBoxOrigin {origin.chunk * Shape::chunk_row_block_scale_bytes, origin.first_row});
}

template <typename Shape>
__device__ inline void copy_nvfp4_expert_input_chunk_tma(
    const Nvfp4InputTensorMaps& input_maps,
    typename Shape::Staging& staging,
    const ChunkRowsOrigin origin)
{
    const std::uint32_t buffer_index = origin.chunk % Shape::chunk_buffer_count;
    auto& chunk_buf = staging.chunk_buffers[buffer_index];
    std::uint64_t* const barrier = &staging.buffer_filled_barriers[buffer_index];

    copy_tensor_map_box_to_shared(
        &chunk_buf.inputs[0][0],
        input_maps.packed_codes,
        barrier,
        TensorMapBoxOrigin {origin.chunk * Shape::chunk_row_packed_bytes, origin.first_row});
    copy_tensor_map_box_to_shared(
        &chunk_buf.input_block_scales[0][0],
        input_maps.block_scales,
        barrier,
        TensorMapBoxOrigin {origin.chunk * Shape::chunk_row_block_scale_bytes, origin.first_row});
}

__device__ inline void project_nvfp4_expert_mma_tile_staged_by_tma(
    const Nvfp4InputTensorMaps& input_maps,
    const Nvfp4WeightTensorMaps& weight_maps,
    const Nvfp4ExpertAccumulatorScales accumulator_scales,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows,
    Nvfp4ExpertTmaGroupedTileShape::Staging& staging)
{
    using Shape = Nvfp4ExpertTmaGroupedTileShape;

    cudaGridDependencySynchronize();

    const std::uint32_t active_tile_count = *tiles.count.elements;
    const std::uint32_t col_tile_count = (output_column_count.value + Shape::columns - 1U) / Shape::columns;
    const std::uint32_t total_work = active_tile_count * col_tile_count;
    const std::uint32_t chunk_count = row_grid_input_column_chunk_count<Shape>(input_column_count);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<nvfp4_k_group_input_columns>(input_column_count);

    for (std::uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const std::uint32_t tile_idx = work / col_tile_count;
        const std::uint32_t col_tile = work % col_tile_count;
        const std::uint32_t first_column = col_tile * Shape::columns;
        const std::uint32_t expert = tiles.experts.elements[tile_idx];
        const std::uint32_t weight_first_row = (expert * output_column_count.value) + first_column;
        const ProjectionTile tile {
            tiles.first_rows.elements[tile_idx],
            tiles.row_counts.elements[tile_idx],
            first_column,
            lesser(Shape::columns, output_column_count.value - first_column),
        };

        init_tma_staged_chunk_barriers<Shape>(staging);

        if (thread_is_in_row_grid_staging_warp<Shape>()) {
            if (threadIdx.x == Shape::mma_threads) {
                const std::uint32_t prefetched = lesser(Shape::chunk_buffer_count, chunk_count);

                for (std::uint32_t chunk = 0U; chunk < prefetched; ++chunk) {
                    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                        &staging.buffer_filled_barriers[chunk], Shape::total_chunk_bytes);
                    copy_nvfp4_expert_weight_chunk_tma<Shape>(
                        weight_maps, staging, ChunkRowsOrigin {chunk, weight_first_row});
                    copy_nvfp4_expert_input_chunk_tma<Shape>(
                        input_maps, staging, ChunkRowsOrigin {chunk, tile.first_row});
                }

                for (std::uint32_t chunk = Shape::chunk_buffer_count; chunk < chunk_count; ++chunk) {
                    const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;
                    cutlass::arch::ClusterBarrier::wait(
                        &staging.buffer_released_barriers[buffer_index], ((chunk / Shape::chunk_buffer_count) - 1U) % 2U);
                    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                        &staging.buffer_filled_barriers[buffer_index], Shape::total_chunk_bytes);
                    copy_nvfp4_expert_weight_chunk_tma<Shape>(
                        weight_maps, staging, ChunkRowsOrigin {chunk, weight_first_row});
                    copy_nvfp4_expert_input_chunk_tma<Shape>(
                        input_maps, staging, ChunkRowsOrigin {chunk, tile.first_row});
                }
            }
        } else {
            typename Shape::Accumulators running_sum_of_segments;
            accumulate_staged_row_grid_chunks<Shape>(
                tile,
                input_column_count,
                segments,
                staging,
                running_sum_of_segments,
                [&](const std::uint32_t buffer_index,
                    const RowGridWarpKGroupPosition position,
                    const auto tile_fills_row_capacity,
                    typename Shape::Accumulators& segment_accumulators) {
                    accumulate_nvfp4_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                        staging.chunk_buffers[buffer_index], position, RowCount {tile.row_count}, segment_accumulators);
                });

            const float* const expert_accumulator_scales = accumulator_scales.scales.elements
                + (static_cast<std::uint64_t>(expert)
                   * (output_column_count.value / accumulator_scales.output_columns_per_scale.value));
            store_row_grid_tile<Shape>(
                tile,
                output_column_count.value,
                running_sum_of_segments,
                ProjectionOutputStore {
                    [expert_accumulator_scales, accumulator_scales](const ProjectionOutputElement element, const float sum) {
                        return __fmul_rn(
                            expert_accumulator_scales[element.output_column / accumulator_scales.output_columns_per_scale.value],
                            sum);
                    },
                    [output_rows](const ProjectionOutputElement element, const float value) {
                        output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
                    },
                });
        }

        invalidate_staged_chunk_barriers<Shape>(staging);
    }
}

template <typename InputRowOf>
__device__ inline void project_nvfp4_expert_mma_tile_gathering_token_rows_staged_by_tma(
    const InputRowOf input_row_operands_of,
    const Nvfp4WeightTensorMaps& weight_maps,
    const Nvfp4ExpertAccumulatorScales accumulator_scales,
    const ExpertTiles tiles,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    __nv_bfloat16* const output_rows,
    Nvfp4ExpertTmaGatheringTileShape::Staging& staging)
{
    using Shape = Nvfp4ExpertTmaGatheringTileShape;

    cudaGridDependencySynchronize();

    const std::uint32_t active_tile_count = *tiles.count.elements;
    const std::uint32_t col_tile_count = (output_column_count.value + Shape::columns - 1U) / Shape::columns;
    const std::uint32_t total_work = active_tile_count * col_tile_count;
    const std::uint32_t chunk_count = row_grid_input_column_chunk_count<Shape>(input_column_count);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<nvfp4_k_group_input_columns>(input_column_count);
    const InputColumnCount packed_row_bytes {input_column_count.value / nvfp4_elements_per_packed_byte};

    for (std::uint32_t work = blockIdx.x; work < total_work; work += gridDim.x) {
        const std::uint32_t tile_idx = work / col_tile_count;
        const std::uint32_t col_tile = work % col_tile_count;
        const std::uint32_t first_column = col_tile * Shape::columns;
        const std::uint32_t expert = tiles.experts.elements[tile_idx];
        const std::uint32_t weight_first_row = (expert * output_column_count.value) + first_column;
        const ProjectionTile tile {
            tiles.first_rows.elements[tile_idx],
            tiles.row_counts.elements[tile_idx],
            first_column,
            lesser(Shape::columns, output_column_count.value - first_column),
        };

        if (threadIdx.x == 0U) {
#pragma unroll
            for (std::uint32_t buffer_index = 0U; buffer_index < Shape::chunk_buffer_count; ++buffer_index) {
                cutlass::arch::ClusterBarrier::init(&staging.buffer_filled_barriers[buffer_index], Shape::staging_threads + 1U);
                cutlass::arch::ClusterBarrier::init(&staging.buffer_released_barriers[buffer_index], Shape::mma_warps);
            }
            cutlass::arch::fence_barrier_init();
        }
        __syncthreads();

        if (thread_is_in_row_grid_staging_warp<Shape>()) {
            const std::uint32_t copying_thread_index = threadIdx.x - Shape::mma_threads;

            for (std::uint32_t chunk = 0U; chunk < chunk_count; ++chunk) {
                const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;
                if (chunk >= Shape::chunk_buffer_count) {
                    cutlass::arch::ClusterBarrier::wait(
                        &staging.buffer_released_barriers[buffer_index], ((chunk / Shape::chunk_buffer_count) - 1U) % 2U);
                }

                if (copying_thread_index == 0U) {
                    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
                        &staging.buffer_filled_barriers[buffer_index], Shape::weight_chunk_bytes);
                    copy_nvfp4_expert_weight_chunk_tma<Shape>(
                        weight_maps, staging, ChunkRowsOrigin {chunk, weight_first_row});
                }

                const std::uint32_t chunk_first_input_column = chunk * Shape::chunk_input_columns;
                stage_rows_of_chunk_from_gathered_rows<
                    Shape::staging_threads,
                    Shape::k_groups_per_chunk * mma_k_group_row_bytes,
                    RowXorSwizzledVectorPlacement>(
                    [&](const std::uint32_t tile_row) { return input_row_operands_of(tile.first_row + tile_row).packed_codes; },
                    RowCount {tile.row_count},
                    packed_row_bytes,
                    chunk_first_input_column / nvfp4_elements_per_packed_byte,
                    staging.chunk_buffers[buffer_index].inputs,
                    copying_thread_index);
                stage_block_scale_rows_of_chunk_from_gathered_rows<Shape::staging_threads>(
                    [&](const std::uint32_t tile_row) { return input_row_operands_of(tile.first_row + tile_row).block_scales; },
                    RowCount {tile.row_count},
                    input_column_count,
                    chunk_first_input_column / nvfp4_k_group_input_columns,
                    staging.chunk_buffers[buffer_index].input_block_scales,
                    copying_thread_index);
                cutlass::arch::cpasync_barrier_arrive_noinc(&staging.buffer_filled_barriers[buffer_index]);
            }

            __pipeline_commit();
            __pipeline_wait_prior(0);
        } else {
            typename Shape::Accumulators running_sum_of_segments;
            accumulate_staged_row_grid_chunks<Shape>(
                tile,
                input_column_count,
                segments,
                staging,
                running_sum_of_segments,
                [&](const std::uint32_t buffer_index,
                    const RowGridWarpKGroupPosition position,
                    const auto tile_fills_row_capacity,
                    typename Shape::Accumulators& segment_accumulators) {
                    accumulate_nvfp4_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                        staging.chunk_buffers[buffer_index], position, RowCount {tile.row_count}, segment_accumulators);
                });

            const float* const expert_accumulator_scales = accumulator_scales.scales.elements
                + (static_cast<std::uint64_t>(expert)
                   * (output_column_count.value / accumulator_scales.output_columns_per_scale.value));
            store_row_grid_tile<Shape>(
                tile,
                output_column_count.value,
                running_sum_of_segments,
                ProjectionOutputStore {
                    [expert_accumulator_scales, accumulator_scales](const ProjectionOutputElement element, const float sum) {
                        return __fmul_rn(
                            expert_accumulator_scales[element.output_column / accumulator_scales.output_columns_per_scale.value],
                            sum);
                    },
                    [output_rows](const ProjectionOutputElement element, const float value) {
                        output_rows[element.projection_output_offset] = __float2bfloat16_rn(value);
                    },
                });
        }

        invalidate_staged_chunk_barriers<Shape>(staging);
    }
}

}

#endif
