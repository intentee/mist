#ifndef MIST_MMA_PROJECTION_TILE_CUH
#define MIST_MMA_PROJECTION_TILE_CUH

#include <cstdint>
#include <cstring>
#include <type_traits>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cutlass.h>
#include <cute/arch/mma_sm120.hpp>
#include <cute/arch/mma_sm80.hpp>
#include <cute/numeric/int.hpp>

#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "linear_dot_row_tiles.cuh"
#include "multiprocessor_occupancy.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t mma_output_columns_per_warp = MIST_MMA_OUTPUT_COLUMNS_PER_WARP;
constexpr std::uint32_t mma_chain_segment_count = MIST_MMA_CHAIN_SEGMENT_COUNT;
constexpr std::uint32_t mma_k_group_row_bytes = MIST_MMA_K_GROUP_ROW_BYTES;
/// Lanes of one quad: `NumThreadsPerQuad` = 4 in the vendored CUTLASS v4.8.1 `cutlass/cutlass.h`, the 4 × 8 lane shape of its m16n8 fragment layouts (`cute/atom/mma_traits_sm80.hpp`).
constexpr std::uint32_t mma_lanes_per_quad = 4;
constexpr std::uint32_t mma_quads_per_warp = threads_per_warp / mma_lanes_per_quad;
constexpr std::uint32_t mma_activation_rows_per_fragment = MIST_MMA_ACTIVATION_ROWS_PER_FRAGMENT;
/// F32 accumulators of one lane: `DRegisters = float[4]` of `SM80_16x8x16_F32BF16BF16F32_TN`, `SM120_16x8x32_TN` and `SM120_16x8x64_TN_VS` in the vendored CUTLASS v4.8.1 `cute/arch/mma_sm80.hpp` and `mma_sm120.hpp`.
constexpr std::uint32_t mma_fragment_accumulators_per_lane = 4;

constexpr std::uint32_t staged_row_vectors_per_k_group = mma_k_group_row_bytes / sizeof(cute::uint128_t);
constexpr std::uint32_t row_grid_tile_staging_warps = MIST_MMA_ROW_GRID_TILE_STAGING_WARPS;
constexpr std::uint32_t row_grid_tile_staging_threads = row_grid_tile_staging_warps * threads_per_warp;
constexpr std::uint32_t row_grid_tile_tma_staging_threads = MIST_MMA_ROW_GRID_TILE_TMA_STAGING_WARPS * threads_per_warp;
/// Registers per thread of the staging warpgroup and of the MMA warps of a row-grid tile staged by tensor maps, set by `setmaxnreg`: `LoadRegisterRequirement` and `MmaRegisterRequirement` of the vendored CUTLASS v4.8.1 `cutlass/gemm/kernel/sm120_gemm_tma_warpspecialized_cooperative_asymmetric_dma.hpp`.
constexpr std::uint32_t row_grid_tile_tma_staging_registers_per_thread = 40;
constexpr std::uint32_t row_grid_tile_tma_mma_registers_per_thread = 232;

static_assert(row_grid_tile_tma_staging_threads == cutlass::NumThreadsPerWarpGroup);
/// The shared-memory alignment of a tensor copy with the 128-byte swizzle, as the vendored CUTLASS v4.8.1 SM120 block-scaled mainloop aligns its TMA-staged operands (`alignas(1024)` in `cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp`).
constexpr std::uint32_t swizzled_shared_destination_alignment_bytes = 1024;
/// Rows of one `ldmatrix` matrix: `SM75_U32x4_LDSM_N` issues `ldmatrix.sync.aligned.x4.m8n8.shared.b16` (vendored CUTLASS v4.8.1 `cute/arch/copy_sm75.hpp`).
constexpr std::uint32_t ldmatrix_matrix_rows = 8;

static_assert(mma_output_columns_per_warp == 2 * mma_quads_per_warp);
static_assert(mma_activation_rows_per_fragment == mma_quads_per_warp);
static_assert(staged_row_vectors_per_k_group == 2);
static_assert(ldmatrix_matrix_rows == mma_activation_rows_per_fragment);
static_assert(mma_output_columns_per_warp == 2 * ldmatrix_matrix_rows);

struct MmaChainSegmentation {
    std::uint32_t k_group_count;
    std::uint32_t k_groups_per_segment;
};

__device__ inline bool chain_segment_is_nonempty(const MmaChainSegmentation segments, const std::uint32_t segment)
{
    return segment * segments.k_groups_per_segment < segments.k_group_count;
}

template <std::uint32_t KGroupInputColumns>
__device__ inline MmaChainSegmentation mma_chain_segmentation_of(const InputColumnCount input_column_count)
{
    const std::uint32_t k_group_count = (input_column_count.value + KGroupInputColumns - 1) / KGroupInputColumns;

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

struct MmaColumnFragmentWeights {
    MmaLaneOperandWords of_output_column;
    MmaLaneOperandWords of_output_column_plus_8;
};

template <
    typename Element,
    typename Instruction,
    std::uint32_t RowFragmentsPerWarp,
    std::uint32_t ColumnFragmentsPerWarp,
    std::uint32_t WarpsAlongRows,
    std::uint32_t WarpsAlongOutputColumns,
    std::uint32_t ChunkInputColumnBytes,
    std::uint32_t ChunkBuffers,
    std::uint32_t StagingThreads>
struct MmaRowGridTileShape {
    using StagedElement = Element;
    using MmaInstruction = Instruction;

    static constexpr MmaTileKind kind = MmaTileKind::RowGrid;
    static constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    static constexpr std::uint32_t chunk_input_columns = ChunkInputColumnBytes / sizeof(Element);

    static_assert(ChunkInputColumnBytes % mma_k_group_row_bytes == 0);

    static constexpr std::uint32_t k_groups_per_chunk = ChunkInputColumnBytes / mma_k_group_row_bytes;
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
    static constexpr std::uint32_t staged_row_stride_vectors = ChunkInputColumnBytes / sizeof(cute::uint128_t);

    static_assert(RowFragmentsPerWarp % 2 == 0);
    static_assert(staged_row_stride_vectors == RowXorSwizzledVectorPlacement::vectors_per_row);

    using Accumulators = float[ColumnFragmentsPerWarp * RowFragmentsPerWarp][mma_fragment_accumulators_per_lane];

    struct ChunkStaging {
        cute::uint128_t inputs[rows][staged_row_stride_vectors];
        cute::uint128_t weights[columns][staged_row_stride_vectors];
    };

    struct Staging {
        ChunkStaging chunk_buffers[ChunkBuffers];
        std::uint64_t buffer_filled_barriers[ChunkBuffers] {};
        std::uint64_t buffer_released_barriers[ChunkBuffers] {};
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

    static constexpr std::uint32_t staged_row_count = columns;
    static constexpr std::uint32_t staged_row_bytes = KGroupsPerRegisterBatch * mma_k_group_row_bytes;
    static constexpr std::uint32_t staged_row_chunks = staged_row_bytes / sizeof(uint4);
    static constexpr std::uint32_t lane_chunk_count = staged_row_count * staged_row_chunks / threads_per_warp;
    static constexpr std::uint32_t warp_staged_bytes = staged_row_count * staged_row_bytes;
    static constexpr std::size_t block_staged_batch_bytes = static_cast<std::size_t>(warp_staged_bytes) * mma_chain_segment_count;
    static constexpr std::size_t block_segment_sums_bytes = static_cast<std::size_t>(mma_chain_segment_count) * RowFragments *
        threads_per_warp * mma_fragment_accumulators_per_lane * sizeof(float);

    static_assert(staged_row_chunks == 2 * mma_lanes_per_quad);
    static_assert(threads_per_warp % staged_row_chunks == 0);
    static_assert(staged_row_count * staged_row_chunks % threads_per_warp == 0);

    using LaneChunks = uint4[lane_chunk_count];

    struct Staging {
        std::uint8_t bytes[block_staged_batch_bytes > block_segment_sums_bytes ? block_staged_batch_bytes : block_segment_sums_bytes];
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
    /// A short tile holds one 8-row fragment: calls of at most 8 rows run on short tiles.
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

template <typename Element, typename Instruction, std::uint32_t KGroupsPerRegisterBatch>
struct MmaRegisterDirectShortTileShape {
    using StagedElement = Element;
    using MmaInstruction = Instruction;

    static constexpr MmaTileKind kind = MmaTileKind::Short;
    static constexpr std::uint32_t k_group_input_columns = mma_k_group_row_bytes / sizeof(Element);
    static constexpr std::uint32_t k_group_input_columns_per_lane = k_group_input_columns / mma_lanes_per_quad;
    static constexpr std::uint32_t k_groups_per_register_batch = KGroupsPerRegisterBatch;
    static constexpr std::uint32_t row_fragments = 1;
    static constexpr std::uint32_t rows = mma_activation_rows_per_fragment;
    static constexpr std::uint32_t columns = mma_output_columns_per_warp;
    static constexpr std::uint32_t threads = mma_chain_segment_count * threads_per_warp;

    using Accumulators = float[1][mma_fragment_accumulators_per_lane];

    struct KGroupOperands {
        MmaLaneOperandWords weights_of_output_column;
        MmaLaneOperandWords weights_of_output_column_plus_8;
        MmaLaneOperandWords inputs_of_row;
    };

    struct Staging {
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

struct ProjectionTileIndex {
    std::uint32_t row_tile;
    std::uint32_t column_tile;
};

__device__ inline ProjectionTileIndex projection_tile_index_of_thread_block()
{
    return ProjectionTileIndex {blockIdx.x, blockIdx.y};
}

template <typename Shape>
__device__ inline ProjectionTile mma_projection_tile_at(
    const ProjectionTileIndex tile_index,
    const std::uint32_t row_count,
    const std::uint32_t output_column_count)
{
    const std::uint32_t first_row = tile_index.row_tile * Shape::rows;
    const std::uint32_t first_column = tile_index.column_tile * Shape::columns;

    return ProjectionTile {
        first_row,
        lesser(Shape::rows, row_count - first_row),
        first_column,
        lesser(Shape::columns, output_column_count - first_column),
    };
}

template <typename Shape>
__device__ inline ProjectionTile mma_projection_tile_of_thread_block(
    const std::uint32_t row_count,
    const std::uint32_t output_column_count)
{
    return mma_projection_tile_at<Shape>(projection_tile_index_of_thread_block(), row_count, output_column_count);
}

struct RowGridWarpKGroupPosition {
    std::uint32_t warp_first_output_column_in_tile;
    std::uint32_t warp_first_input_row_in_tile;
    std::uint32_t k_group_in_chunk;
};

template <typename Shape>
__device__ inline RowGridWarpKGroupPosition row_grid_warp_k_group_position(const std::uint32_t k_group_in_chunk)
{
    const std::uint32_t warp = threadIdx.x / threads_per_warp;

    return RowGridWarpKGroupPosition {
        (warp % Shape::warps_along_output_columns) * Shape::columns_per_warp,
        (warp / Shape::warps_along_output_columns) * Shape::rows_per_warp,
        k_group_in_chunk,
    };
}

struct MmaRowFragmentPairInputs {
    MmaLaneOperandWords of_first_fragment;
    MmaLaneOperandWords of_second_fragment;
};

__device__ inline std::uint32_t ldmatrix_matrix_addressed_by_lane()
{
    return (threadIdx.x % threads_per_warp) / ldmatrix_matrix_rows;
}

__device__ inline std::uint32_t ldmatrix_row_addressed_by_lane()
{
    return threadIdx.x % ldmatrix_matrix_rows;
}

template <typename Shape>
__device__ inline MmaColumnFragmentWeights loaded_column_fragment_weights(
    const typename Shape::ChunkStaging& staging,
    const RowGridWarpKGroupPosition position,
    const std::uint32_t column_fragment_in_warp)
{
    const std::uint32_t matrix = ldmatrix_matrix_addressed_by_lane();
    const std::uint32_t weight_row = position.warp_first_output_column_in_tile +
                                     (column_fragment_in_warp * mma_output_columns_per_warp) +
                                     ((matrix % 2) * ldmatrix_matrix_rows) + ldmatrix_row_addressed_by_lane();
    MmaColumnFragmentWeights weights {};

    cute::SM75_U32x4_LDSM_N::copy(
        staging.weights[weight_row][RowXorSwizzledVectorPlacement::staged_slot_in_row(ChunkVectorCoordinate {
            weight_row, (position.k_group_in_chunk * staged_row_vectors_per_k_group) + (matrix / 2)})],
        weights.of_output_column.lower_k_half_word,
        weights.of_output_column_plus_8.lower_k_half_word,
        weights.of_output_column.upper_k_half_word,
        weights.of_output_column_plus_8.upper_k_half_word);

    return weights;
}

template <typename Shape>
__device__ inline MmaRowFragmentPairInputs loaded_row_fragment_pair_inputs(
    const typename Shape::ChunkStaging& staging,
    const RowGridWarpKGroupPosition position,
    const std::uint32_t row_fragment_pair_in_warp)
{
    const std::uint32_t matrix = ldmatrix_matrix_addressed_by_lane();
    const std::uint32_t input_row = position.warp_first_input_row_in_tile +
                                    (row_fragment_pair_in_warp * 2 * mma_activation_rows_per_fragment) +
                                    ((matrix / 2) * ldmatrix_matrix_rows) + ldmatrix_row_addressed_by_lane();
    MmaRowFragmentPairInputs inputs {};

    cute::SM75_U32x4_LDSM_N::copy(
        staging.inputs[input_row][RowXorSwizzledVectorPlacement::staged_slot_in_row(ChunkVectorCoordinate {
            input_row, (position.k_group_in_chunk * staged_row_vectors_per_k_group) + (matrix % 2)})],
        inputs.of_first_fragment.lower_k_half_word,
        inputs.of_first_fragment.upper_k_half_word,
        inputs.of_second_fragment.lower_k_half_word,
        inputs.of_second_fragment.upper_k_half_word);

    return inputs;
}

template <bool TileFillsRowCapacity>
__device__ inline bool row_fragment_has_any_held_row(const std::uint32_t fragment_first_row_in_tile, const RowCount held_row_count)
{
    return TileFillsRowCapacity || fragment_first_row_in_tile < held_row_count.value;
}

template <typename Shape, bool TileFillsRowCapacity>
__device__ inline void accumulate_row_grid_k_group(
    const typename Shape::ChunkStaging& staging,
    const RowGridWarpKGroupPosition position,
    const RowCount held_row_count,
    typename Shape::Accumulators& segment_accumulators)
{
    MmaRowFragmentPairInputs inputs_of_row_fragment_pairs[Shape::row_fragments / 2] {};

#pragma unroll
    for (std::uint32_t row_fragment_pair = 0; row_fragment_pair < Shape::row_fragments / 2; ++row_fragment_pair) {
        inputs_of_row_fragment_pairs[row_fragment_pair] = loaded_row_fragment_pair_inputs<Shape>(staging, position, row_fragment_pair);
    }

#pragma unroll
    for (std::uint32_t column_fragment = 0; column_fragment < Shape::column_fragments_per_warp; ++column_fragment) {
        const MmaColumnFragmentWeights weights = loaded_column_fragment_weights<Shape>(staging, position, column_fragment);

#pragma unroll
        for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
            if (row_fragment_has_any_held_row<TileFillsRowCapacity>(
                    position.warp_first_input_row_in_tile + (row_fragment * mma_activation_rows_per_fragment), held_row_count)) {
                const MmaRowFragmentPairInputs& pair_inputs = inputs_of_row_fragment_pairs[row_fragment / 2];

                multiply_accumulate_mma_k_group<Shape>(
                    weights.of_output_column,
                    weights.of_output_column_plus_8,
                    row_fragment % 2 == 0 ? pair_inputs.of_first_fragment : pair_inputs.of_second_fragment,
                    segment_accumulators[(column_fragment * Shape::row_fragments) + row_fragment]);
            }
        }
    }
}

struct RowGridSegmentBoundary {
    std::uint32_t first_k_group_of_next_segment;
};

struct ChunkKGroupRange {
    std::uint32_t first_k_group;
    std::uint32_t k_group_count;
};

template <typename Shape, bool ChunkFillsKGroupCapacityWithinOneSegment, typename AccumulateKGroup>
__device__ inline void accumulate_segmented_row_grid_k_group_range(
    const ChunkKGroupRange chunk_k_groups,
    const MmaChainSegmentation segments,
    RowGridSegmentBoundary& segment_boundary,
    typename Shape::Accumulators& segment_accumulators,
    typename Shape::Accumulators& running_sum_of_segments,
    const AccumulateKGroup accumulate_k_group)
{
#pragma unroll
    for (std::uint32_t k_group_in_chunk = 0; k_group_in_chunk < Shape::k_groups_per_chunk; ++k_group_in_chunk) {
        if (ChunkFillsKGroupCapacityWithinOneSegment || k_group_in_chunk < chunk_k_groups.k_group_count) {
            if (!ChunkFillsKGroupCapacityWithinOneSegment && chunk_k_groups.first_k_group + k_group_in_chunk == segment_boundary.first_k_group_of_next_segment) {
                move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
                segment_boundary.first_k_group_of_next_segment += segments.k_groups_per_segment;
            }

            accumulate_k_group(k_group_in_chunk);
        }
    }
}

template <typename Shape, typename AccumulateKGroup>
__device__ inline void accumulate_row_grid_chunk(
    const std::uint32_t chunk_first_k_group,
    const MmaChainSegmentation segments,
    RowGridSegmentBoundary& segment_boundary,
    typename Shape::Accumulators& segment_accumulators,
    typename Shape::Accumulators& running_sum_of_segments,
    const AccumulateKGroup accumulate_k_group)
{
    if (chunk_first_k_group == segment_boundary.first_k_group_of_next_segment) {
        move_segment_into_running_sum(segment_accumulators, running_sum_of_segments);
        segment_boundary.first_k_group_of_next_segment += segments.k_groups_per_segment;
    }

    const ChunkKGroupRange chunk_k_groups {
        chunk_first_k_group,
        lesser(Shape::k_groups_per_chunk, segments.k_group_count - chunk_first_k_group),
    };

    if (chunk_k_groups.k_group_count == Shape::k_groups_per_chunk &&
        chunk_first_k_group + Shape::k_groups_per_chunk <= segment_boundary.first_k_group_of_next_segment) {
        accumulate_segmented_row_grid_k_group_range<Shape, true>(
            chunk_k_groups, segments, segment_boundary, segment_accumulators, running_sum_of_segments, accumulate_k_group);
    } else {
        accumulate_segmented_row_grid_k_group_range<Shape, false>(
            chunk_k_groups, segments, segment_boundary, segment_accumulators, running_sum_of_segments, accumulate_k_group);
    }
}

struct RowGridChunkCopy {
    std::uint32_t chunk_first_input_column;
    std::uint32_t buffer_index;
    std::uint32_t copying_thread_index;
};

template <typename Shape>
__device__ inline std::uint32_t row_grid_input_column_chunk_count(const InputColumnCount input_column_count)
{
    return (input_column_count.value + Shape::chunk_input_columns - 1) / Shape::chunk_input_columns;
}

template <typename Shape>
__device__ inline bool thread_is_in_row_grid_staging_warp()
{
    return threadIdx.x >= Shape::mma_threads;
}

struct TensorMapBoxOrigin {
    std::uint32_t byte_in_row;
    std::uint32_t row;
};

__device__ inline void copy_tensor_map_box_to_shared(
    void* const destination,
    const CUtensorMap& tensor_map,
    std::uint64_t* const filled_barrier,
    const TensorMapBoxOrigin origin)
{
    cute::SM90_TMA_LOAD_2D::copy(
        &tensor_map,
        filled_barrier,
        static_cast<std::uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
        destination,
        static_cast<std::int32_t>(origin.byte_in_row),
        static_cast<std::int32_t>(origin.row));
}

template <typename Shape>
__device__ inline void init_tma_staged_chunk_barriers(typename Shape::Staging& staging)
{
    if (threadIdx.x == 0) {
#pragma unroll
        for (std::uint32_t buffer_index = 0; buffer_index < Shape::chunk_buffer_count; ++buffer_index) {
            cutlass::arch::ClusterBarrier::init(&staging.buffer_filled_barriers[buffer_index], 1);
            cutlass::arch::ClusterBarrier::init(&staging.buffer_released_barriers[buffer_index], Shape::mma_warps);
        }

        cutlass::arch::fence_barrier_init();
    }

    __syncthreads();
}

template <typename Shape, typename AccumulateKGroup>
__device__ inline void accumulate_staged_row_grid_chunks(
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    typename Shape::Staging& staging,
    typename Shape::Accumulators& sum_of_segments,
    const AccumulateKGroup accumulate_k_group)
{
    const std::uint32_t chunk_count = row_grid_input_column_chunk_count<Shape>(input_column_count);
    typename Shape::Accumulators segment_accumulators;
    RowGridSegmentBoundary segment_boundary {segments.k_groups_per_segment};

    set_to_zero(segment_accumulators);
    set_to_zero(sum_of_segments);

    const auto accumulate_chunks = [&](const auto tile_fills_row_capacity) {
        for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

            cutlass::arch::ClusterBarrier::wait(
                &staging.buffer_filled_barriers[buffer_index], (chunk / Shape::chunk_buffer_count) % 2);
            accumulate_row_grid_chunk<Shape>(
                chunk * Shape::k_groups_per_chunk,
                segments,
                segment_boundary,
                segment_accumulators,
                sum_of_segments,
                [&](const std::uint32_t k_group_in_chunk) {
                    accumulate_k_group(
                        buffer_index,
                        row_grid_warp_k_group_position<Shape>(k_group_in_chunk),
                        tile_fills_row_capacity,
                        segment_accumulators);
                });
            __syncwarp();

            if (threadIdx.x % threads_per_warp == 0) {
                cutlass::arch::ClusterBarrier::arrive(&staging.buffer_released_barriers[buffer_index]);
            }
        }
    };

    if (tile.row_count == Shape::rows) {
        accumulate_chunks(std::true_type {});
    } else {
        accumulate_chunks(std::false_type {});
    }

    move_segment_into_running_sum(segment_accumulators, sum_of_segments);
}

template <typename Shape, typename StageWeights, typename StageInputs>
__device__ inline void stage_row_grid_chunks(
    const InputColumnCount input_column_count,
    typename Shape::Staging& staging,
    const StageWeights stage_weights,
    const StageInputs stage_inputs)
{
    const std::uint32_t copying_thread_index = threadIdx.x - Shape::mma_threads;
    const std::uint32_t chunk_count = row_grid_input_column_chunk_count<Shape>(input_column_count);
    const std::uint32_t prefetched_chunk_count = lesser(Shape::chunk_buffer_count, chunk_count);

    for (std::uint32_t chunk = 0; chunk < prefetched_chunk_count; ++chunk) {
        stage_weights(RowGridChunkCopy {chunk * Shape::chunk_input_columns, chunk, copying_thread_index});
    }

    cudaGridDependencySynchronize();

    for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

        if (chunk >= Shape::chunk_buffer_count) {
            cutlass::arch::ClusterBarrier::wait(
                &staging.buffer_released_barriers[buffer_index], ((chunk / Shape::chunk_buffer_count) - 1) % 2);
            stage_weights(RowGridChunkCopy {chunk * Shape::chunk_input_columns, buffer_index, copying_thread_index});
        }

        stage_inputs(RowGridChunkCopy {chunk * Shape::chunk_input_columns, buffer_index, copying_thread_index});
        cutlass::arch::cpasync_barrier_arrive_noinc(&staging.buffer_filled_barriers[buffer_index]);
    }

    __pipeline_commit();
    __pipeline_wait_prior(0);
}

template <typename Shape, typename StageWeights, typename StageInputs, typename AccumulateKGroup>
__device__ inline void stage_and_accumulate_row_grid_chunks(
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    typename Shape::Staging& staging,
    const StageWeights stage_weights,
    const StageInputs stage_inputs,
    typename Shape::Accumulators& sum_of_segments,
    const AccumulateKGroup accumulate_k_group)
{
    if (threadIdx.x == 0) {
#pragma unroll
        for (std::uint32_t buffer_index = 0; buffer_index < Shape::chunk_buffer_count; ++buffer_index) {
            cutlass::arch::ClusterBarrier::init(&staging.buffer_filled_barriers[buffer_index], row_grid_tile_staging_threads);
            cutlass::arch::ClusterBarrier::init(&staging.buffer_released_barriers[buffer_index], Shape::mma_warps);
        }

        cutlass::arch::fence_barrier_init();
    }

    __syncthreads();

    if (thread_is_in_row_grid_staging_warp<Shape>()) {
        stage_row_grid_chunks<Shape>(input_column_count, staging, stage_weights, stage_inputs);
    } else {
        cudaGridDependencySynchronize();
        accumulate_staged_row_grid_chunks<Shape>(tile, input_column_count, segments, staging, sum_of_segments, accumulate_k_group);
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
    stage_and_accumulate_row_grid_chunks<Shape>(
        tile,
        input_column_count,
        mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count),
        staging,
        [&](const RowGridChunkCopy chunk_copy) {
            stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::chunk_input_columns, RowXorSwizzledVectorPlacement>(
                weight_rows.elements + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value),
                RowCount {tile.column_count},
                input_column_count,
                chunk_copy.chunk_first_input_column,
                staging.chunk_buffers[chunk_copy.buffer_index].weights,
                chunk_copy.copying_thread_index);
        },
        [&](const RowGridChunkCopy chunk_copy) {
            stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::chunk_input_columns, RowXorSwizzledVectorPlacement>(
                input_rows + (static_cast<std::uint64_t>(tile.first_row) * input_column_count.value),
                RowCount {tile.row_count},
                input_column_count,
                chunk_copy.chunk_first_input_column,
                staging.chunk_buffers[chunk_copy.buffer_index].inputs,
                chunk_copy.copying_thread_index);
        },
        running_sum_of_segments,
        [&](const std::uint32_t buffer_index,
            const RowGridWarpKGroupPosition position,
            const auto tile_fills_row_capacity,
            typename Shape::Accumulators& segment_accumulators) {
            accumulate_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                staging.chunk_buffers[buffer_index], position, RowCount {tile.row_count}, segment_accumulators);
        });
}

struct RowGridKSegmentRange {
    std::uint32_t first_k_group;
    std::uint32_t end_k_group;
};

template <typename Shape>
__device__ inline void accumulate_row_grid_tile_k_segment(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const ProjectionTile tile,
    const RowGridKSegmentRange segment_range,
    typename Shape::Staging& staging,
    typename Shape::Accumulators& segment_accumulators)
{
    set_to_zero(segment_accumulators);

    const std::uint32_t segment_k_group_count = segment_range.end_k_group - segment_range.first_k_group;
    if (segment_k_group_count == 0U) {
        cudaGridDependencySynchronize();
        return;
    }

    const std::uint32_t local_chunk_count =
        (segment_k_group_count + Shape::k_groups_per_chunk - 1U) / Shape::k_groups_per_chunk;

    if (threadIdx.x == 0U) {
#pragma unroll
        for (std::uint32_t buffer_index = 0U; buffer_index < Shape::chunk_buffer_count; ++buffer_index) {
            cutlass::arch::ClusterBarrier::init(&staging.buffer_filled_barriers[buffer_index], row_grid_tile_staging_threads);
            cutlass::arch::ClusterBarrier::init(&staging.buffer_released_barriers[buffer_index], Shape::mma_warps);
        }

        cutlass::arch::fence_barrier_init();
    }

    __syncthreads();

    if (thread_is_in_row_grid_staging_warp<Shape>()) {
        const std::uint32_t copying_thread_index = threadIdx.x - Shape::mma_threads;
        const std::uint32_t prefetched_chunk_count = lesser(Shape::chunk_buffer_count, local_chunk_count);

        for (std::uint32_t local_chunk = 0U; local_chunk < prefetched_chunk_count; ++local_chunk) {
            const std::uint32_t chunk_first_input_column =
                (segment_range.first_k_group + (local_chunk * Shape::k_groups_per_chunk)) * Shape::k_group_input_columns;
            stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::chunk_input_columns, RowXorSwizzledVectorPlacement>(
                weight_rows.elements + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value),
                RowCount {tile.column_count},
                input_column_count,
                chunk_first_input_column,
                staging.chunk_buffers[local_chunk].weights,
                copying_thread_index);
        }

        cudaGridDependencySynchronize();

        for (std::uint32_t local_chunk = 0U; local_chunk < local_chunk_count; ++local_chunk) {
            const std::uint32_t buffer_index = local_chunk % Shape::chunk_buffer_count;
            const std::uint32_t chunk_first_input_column =
                (segment_range.first_k_group + (local_chunk * Shape::k_groups_per_chunk)) * Shape::k_group_input_columns;

            if (local_chunk >= Shape::chunk_buffer_count) {
                cutlass::arch::ClusterBarrier::wait(
                    &staging.buffer_released_barriers[buffer_index], ((local_chunk / Shape::chunk_buffer_count) - 1U) % 2U);
                stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::chunk_input_columns, RowXorSwizzledVectorPlacement>(
                    weight_rows.elements + (static_cast<std::uint64_t>(tile.first_column) * input_column_count.value),
                    RowCount {tile.column_count},
                    input_column_count,
                    chunk_first_input_column,
                    staging.chunk_buffers[buffer_index].weights,
                    copying_thread_index);
            }

            stage_rows_of_chunk<row_grid_tile_staging_threads, Shape::chunk_input_columns, RowXorSwizzledVectorPlacement>(
                input_rows + (static_cast<std::uint64_t>(tile.first_row) * input_column_count.value),
                RowCount {tile.row_count},
                input_column_count,
                chunk_first_input_column,
                staging.chunk_buffers[buffer_index].inputs,
                copying_thread_index);
            cutlass::arch::cpasync_barrier_arrive_noinc(&staging.buffer_filled_barriers[buffer_index]);
        }

        __pipeline_commit();
        __pipeline_wait_prior(0);
    } else {
        cudaGridDependencySynchronize();

        const auto accumulate_chunks = [&](const auto tile_fills_row_capacity) {
            for (std::uint32_t local_chunk = 0U; local_chunk < local_chunk_count; ++local_chunk) {
                const std::uint32_t buffer_index = local_chunk % Shape::chunk_buffer_count;
                const std::uint32_t chunk_first_k_group =
                    segment_range.first_k_group + (local_chunk * Shape::k_groups_per_chunk);
                const std::uint32_t chunk_k_group_count =
                    lesser(Shape::k_groups_per_chunk, segment_range.end_k_group - chunk_first_k_group);

                cutlass::arch::ClusterBarrier::wait(
                    &staging.buffer_filled_barriers[buffer_index], (local_chunk / Shape::chunk_buffer_count) % 2U);

#pragma unroll
                for (std::uint32_t k_group_in_chunk = 0U; k_group_in_chunk < Shape::k_groups_per_chunk; ++k_group_in_chunk) {
                    if (k_group_in_chunk < chunk_k_group_count) {
                        accumulate_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                            staging.chunk_buffers[buffer_index],
                            row_grid_warp_k_group_position<Shape>(k_group_in_chunk),
                            RowCount {tile.row_count},
                            segment_accumulators);
                    }
                }
                __syncwarp();

                if (threadIdx.x % threads_per_warp == 0U) {
                    cutlass::arch::ClusterBarrier::arrive(&staging.buffer_released_barriers[buffer_index]);
                }
            }
        };

        if (tile.row_count == Shape::rows) {
            accumulate_chunks(std::true_type {});
        } else {
            accumulate_chunks(std::false_type {});
        }
    }
}

struct TileClampedOutputElement {
    ProjectionOutputElement element;
    bool is_in_tile;
};

template <typename Shape, typename Store>
__device__ inline void store_row_grid_tile(
    const ProjectionTile tile,
    const std::uint32_t output_column_count,
    typename Shape::Accumulators& accumulators,
    const Store store)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_row_in_fragment = (lane % mma_lanes_per_quad) * 2;
    const std::uint32_t warp = threadIdx.x / threads_per_warp;
    const std::uint32_t warp_first_output_column_in_tile = (warp % Shape::warps_along_output_columns) * Shape::columns_per_warp;
    const std::uint32_t warp_first_row = (warp / Shape::warps_along_output_columns) * Shape::rows_per_warp;
    const auto tile_clamped_element_of = [&](const std::uint32_t fragment, const std::uint32_t accumulator) {
        const std::uint32_t column_fragment = fragment / Shape::row_fragments;
        const std::uint32_t row_fragment = fragment % Shape::row_fragments;
        const std::uint32_t tile_output_column = warp_first_output_column_in_tile + (column_fragment * mma_output_columns_per_warp) +
                                                 quad + ((accumulator / 2) * mma_quads_per_warp);
        const std::uint32_t tile_row = warp_first_row + (row_fragment * mma_activation_rows_per_fragment)
            + lane_first_row_in_fragment + (accumulator % 2);
        const std::uint32_t row = tile.first_row + lesser(tile_row, tile.row_count - 1);
        const std::uint32_t output_column = tile.first_column + lesser(tile_output_column, tile.column_count - 1);

        return TileClampedOutputElement {
            ProjectionOutputElement {(static_cast<std::uint64_t>(row) * output_column_count) + output_column, row, output_column},
            tile_row < tile.row_count && tile_output_column < tile.column_count,
        };
    };

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < Shape::column_fragments_per_warp * Shape::row_fragments; ++fragment) {
#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
            accumulators[fragment][accumulator] =
                store.output_value_of_sum(tile_clamped_element_of(fragment, accumulator).element, accumulators[fragment][accumulator]);
        }
    }

#pragma unroll
    for (std::uint32_t fragment = 0; fragment < Shape::column_fragments_per_warp * Shape::row_fragments; ++fragment) {
#pragma unroll
        for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
            const TileClampedOutputElement clamped = tile_clamped_element_of(fragment, accumulator);

            if (clamped.is_in_tile) {
                store.write_output_value(clamped.element, accumulators[fragment][accumulator]);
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

            const ProjectionOutputElement element {
                (static_cast<std::uint64_t>(tile.first_row + tile_row) * output_column_count.value) + output_column,
                tile.first_row + tile_row,
                output_column,
            };

            store.write_output_value(element, store.output_value_of_sum(element, fragment_accumulators[accumulator]));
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
struct TallTileRows {
    const typename Shape::StagedElement* input_rows;
    WeightRows<const typename Shape::StagedElement> weight_rows;
    InputColumnCount input_column_count;
    ProjectionTile tile;
    std::uint32_t in_bounds_row_fragment_count;
};

struct LaneChunkRange {
    std::uint32_t first_lane_chunk;
    std::uint32_t end_lane_chunk;
};

struct StagedOperandPosition {
    std::uint32_t staged_row;
    std::uint32_t k_group_in_batch;
};

template <typename Shape>
__device__ inline std::uint32_t staged_row_swizzle(const std::uint32_t staged_row)
{
    return 2 * (staged_row % mma_lanes_per_quad);
}

template <typename Shape>
__device__ inline std::size_t staged_chunk_byte_offset(const std::uint32_t staged_row, const std::uint32_t row_chunk)
{
    return (static_cast<std::size_t>((threadIdx.x / threads_per_warp) * Shape::staged_row_count) + staged_row) *
               Shape::staged_row_bytes +
           ((row_chunk ^ staged_row_swizzle<Shape>(staged_row)) * sizeof(uint4));
}

template <typename Shape>
__device__ inline bool staged_row_is_in_bounds(const TallTileRows<Shape>& rows, const std::uint32_t staged_row)
{
    return staged_row < rows.tile.column_count;
}

template <typename Shape>
__device__ inline const typename Shape::StagedElement* staged_row_source(
    const TallTileRows<Shape>& rows,
    const std::uint32_t staged_row)
{
    const std::uint64_t row_elements = rows.input_column_count.value;

    return rows.weight_rows.elements +
           (static_cast<std::uint64_t>(rows.tile.first_column + lesser(staged_row, rows.tile.column_count - 1)) *
            row_elements);
}

template <typename Shape>
__device__ inline uint4 loaded_row_chunk(
    const typename Shape::StagedElement* const row,
    const std::uint32_t first_column,
    const InputColumnCount input_column_count)
{
    constexpr std::uint32_t word_columns = sizeof(MmaLaneOperandWords) / sizeof(typename Shape::StagedElement);
    uint4 chunk {};

    if (first_column + word_columns < input_column_count.value) {
        std::memcpy(&chunk, __builtin_assume_aligned(row + first_column, sizeof(uint4)), sizeof(chunk));
    } else if (first_column < input_column_count.value) {
        std::memcpy(&chunk, __builtin_assume_aligned(row + first_column, sizeof(MmaLaneOperandWords)), sizeof(MmaLaneOperandWords));
    }

    return chunk;
}

template <typename Shape>
__device__ inline void load_batch_chunks(
    typename Shape::LaneChunks& chunks,
    const TallTileRows<Shape>& rows,
    const std::uint32_t batch_first_k_group)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    constexpr std::uint32_t chunk_columns = sizeof(uint4) / sizeof(typename Shape::StagedElement);

#pragma unroll
    for (std::uint32_t lane_chunk = 0; lane_chunk < Shape::lane_chunk_count; ++lane_chunk) {
        const std::uint32_t warp_chunk = (lane_chunk * threads_per_warp) + lane;
        const std::uint32_t staged_row = warp_chunk / Shape::staged_row_chunks;

        if (staged_row_is_in_bounds(rows, staged_row)) {
            chunks[lane_chunk] = loaded_row_chunk<Shape>(
                staged_row_source(rows, staged_row),
                (batch_first_k_group * Shape::k_group_input_columns) + ((warp_chunk % Shape::staged_row_chunks) * chunk_columns),
                rows.input_column_count);
        }
    }
}

template <typename Shape>
__device__ inline void store_batch_chunks(typename Shape::Staging& staging, const typename Shape::LaneChunks& chunks)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;

#pragma unroll
    for (std::uint32_t lane_chunk = 0; lane_chunk < Shape::lane_chunk_count; ++lane_chunk) {
        const std::uint32_t warp_chunk = (lane_chunk * threads_per_warp) + lane;

        std::memcpy(
            __builtin_assume_aligned(
                &staging.bytes[staged_chunk_byte_offset<Shape>(warp_chunk / Shape::staged_row_chunks, warp_chunk % Shape::staged_row_chunks)],
                sizeof(uint4)),
            &chunks[lane_chunk],
            sizeof(uint4));
    }
}

template <typename Shape>
__device__ inline MmaLaneOperandWords staged_lane_operand_words(
    const typename Shape::Staging& staging,
    const StagedOperandPosition position)
{
    const std::uint32_t lane_in_quad = threadIdx.x % mma_lanes_per_quad;
    const std::uint32_t row_word = (position.k_group_in_batch * mma_lanes_per_quad) + lane_in_quad;
    MmaLaneOperandWords words {};

    std::memcpy(
        &words,
        __builtin_assume_aligned(
            &staging.bytes[staged_chunk_byte_offset<Shape>(position.staged_row, row_word / 2) + ((row_word % 2) * sizeof(MmaLaneOperandWords))],
            sizeof(MmaLaneOperandWords)),
        sizeof(words));

    return words;
}

template <typename Shape>
__device__ inline void multiply_accumulate_staged_batch(
    const typename Shape::Staging& staging,
    const TallTileRows<Shape>& rows,
    const typename Shape::StagedElement* const (&input_rows_of_fragments)[Shape::row_fragments],
    const std::uint32_t batch_first_k_group,
    const std::uint32_t batch_k_group_count,
    typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_in_quad_offset = (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane;

#pragma unroll
    for (std::uint32_t k_group_in_batch = 0; k_group_in_batch < Shape::k_groups_per_register_batch; ++k_group_in_batch) {
        if (k_group_in_batch < batch_k_group_count) {
            const MmaLaneOperandWords weights_of_output_column =
                staged_lane_operand_words<Shape>(staging, StagedOperandPosition {quad, k_group_in_batch});
            const MmaLaneOperandWords weights_of_output_column_plus_8 =
                staged_lane_operand_words<Shape>(staging, StagedOperandPosition {quad + mma_quads_per_warp, k_group_in_batch});
            const std::uint32_t lane_input_column =
                ((batch_first_k_group + k_group_in_batch) * Shape::k_group_input_columns) + lane_in_quad_offset;

#pragma unroll
            for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
                if (row_fragment < rows.in_bounds_row_fragment_count) {
                    multiply_accumulate_mma_k_group<Shape>(
                        weights_of_output_column,
                        weights_of_output_column_plus_8,
                        loaded_mma_lane_operand_words(
                            input_rows_of_fragments[row_fragment], lane_input_column, rows.input_column_count),
                        segment_accumulators[row_fragment]);
                }
            }
        }
    }
}

template <typename Shape>
__device__ inline std::size_t tall_segment_sum_byte_offset(
    const std::uint32_t segment,
    const std::uint32_t row_fragment,
    const std::uint32_t lane)
{
    return ((((static_cast<std::size_t>(segment) * Shape::row_fragments) + row_fragment) * threads_per_warp) + lane) *
           mma_fragment_accumulators_per_lane * sizeof(float);
}

template <typename Shape, typename Store>
__device__ inline void sum_tall_tile_segments_and_store(
    typename Shape::Staging& staging,
    const typename Shape::Accumulators& segment_accumulators,
    const MmaChainSegmentation segments,
    const TallTileRows<Shape>& rows,
    const OutputColumnCount output_column_count,
    const Store store)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t segment = threadIdx.x / threads_per_warp;

    __syncthreads();

#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        std::memcpy(
            &staging.bytes[tall_segment_sum_byte_offset<Shape>(segment, row_fragment, lane)],
            &segment_accumulators[row_fragment],
            sizeof(segment_accumulators[row_fragment]));
    }

    __syncthreads();

    for (std::uint32_t row_fragment = segment; row_fragment < rows.in_bounds_row_fragment_count;
         row_fragment += mma_chain_segment_count) {
        float sums_of_segments[mma_fragment_accumulators_per_lane] {};

        for (std::uint32_t summed_segment = 0; summed_segment < mma_chain_segment_count; ++summed_segment) {
            if (chain_segment_is_nonempty(segments, summed_segment)) {
                float staged_sums[mma_fragment_accumulators_per_lane];

                std::memcpy(
                    &staged_sums,
                    &staging.bytes[tall_segment_sum_byte_offset<Shape>(summed_segment, row_fragment, lane)],
                    sizeof(staged_sums));

#pragma unroll
                for (std::uint32_t accumulator = 0; accumulator < mma_fragment_accumulators_per_lane; ++accumulator) {
                    sums_of_segments[accumulator] = __fadd_rn(sums_of_segments[accumulator], staged_sums[accumulator]);
                }
            }
        }

        store_mma_fragment(rows.tile, output_column_count, row_fragment, sums_of_segments, store);
    }
}

template <typename Shape, typename Store>
__device__ inline void project_tall_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    const ProjectionTile tile = mma_projection_tile_at<Shape>(tile_index, row_count.value, output_column_count.value);
    const MmaChainSegmentation segments = mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const TallTileRows<Shape> rows {
        input_rows,
        weight_rows,
        input_column_count,
        tile,
        (tile.row_count + mma_activation_rows_per_fragment - 1) / mma_activation_rows_per_fragment,
    };
    const std::uint32_t quad = (threadIdx.x % threads_per_warp) / mma_lanes_per_quad;
    const typename Shape::StagedElement* input_rows_of_fragments[Shape::row_fragments];
#pragma unroll
    for (std::uint32_t row_fragment = 0; row_fragment < Shape::row_fragments; ++row_fragment) {
        const std::uint32_t tile_row = lesser((row_fragment * mma_activation_rows_per_fragment) + quad, tile.row_count - 1);
        input_rows_of_fragments[row_fragment] =
            input_rows + (static_cast<std::uint64_t>(tile.first_row + tile_row) * input_column_count.value);
    }

    typename Shape::Accumulators segment_accumulators;
    typename Shape::LaneChunks chunks {};

    set_to_zero(segment_accumulators);
    if (first_k_group < end_k_group) {
        load_batch_chunks(chunks, rows, first_k_group);
    }
    cudaGridDependencySynchronize();

    for (std::uint32_t batch_first_k_group = first_k_group; batch_first_k_group < end_k_group;
         batch_first_k_group += Shape::k_groups_per_register_batch) {
        const std::uint32_t next_batch_first_k_group = batch_first_k_group + Shape::k_groups_per_register_batch;

        __syncwarp();
        store_batch_chunks<Shape>(staging, chunks);
        __syncwarp();

        if (next_batch_first_k_group < end_k_group) {
            load_batch_chunks(chunks, rows, next_batch_first_k_group);
        }

        multiply_accumulate_staged_batch<Shape>(
            staging, rows, input_rows_of_fragments, batch_first_k_group, end_k_group - batch_first_k_group, segment_accumulators);
    }

    sum_tall_tile_segments_and_store(staging, segment_accumulators, segments, rows, output_column_count, store);
}

template <typename Shape, typename Store>
__device__ inline void project_register_direct_short_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    using KGroupOperands = typename Shape::KGroupOperands;

    const ProjectionTile tile = mma_projection_tile_at<Shape>(tile_index, row_count.value, output_column_count.value);
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_in_quad_offset = (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane;
    const MmaChainSegmentation segments = mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
    const std::uint32_t first_k_group = (threadIdx.x / threads_per_warp) * segments.k_groups_per_segment;
    const std::uint32_t end_k_group = lesser(first_k_group + segments.k_groups_per_segment, segments.k_group_count);
    const typename Shape::StagedElement* const weight_row_col = weight_rows.elements
        + (static_cast<std::uint64_t>(tile.first_column + lesser(quad, tile.column_count - 1)) * input_column_count.value);
    const typename Shape::StagedElement* const weight_row_col_plus_8 = weight_rows.elements
        + (static_cast<std::uint64_t>(tile.first_column + lesser(quad + mma_quads_per_warp, tile.column_count - 1))
           * input_column_count.value);
    const typename Shape::StagedElement* const inputs_of_row = input_rows
        + (static_cast<std::uint64_t>(tile.first_row + lesser(quad, tile.row_count - 1)) * input_column_count.value);

    typename Shape::Accumulators segment_accumulators;
    KGroupOperands next_operands[Shape::k_groups_per_register_batch] {};

    set_to_zero(segment_accumulators);

#pragma unroll
    for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
        const std::uint32_t k_group = first_k_group + batch_group;
        if (k_group < end_k_group) {
            const std::uint32_t column = (k_group * Shape::k_group_input_columns) + lane_in_quad_offset;
            next_operands[batch_group].weights_of_output_column =
                loaded_mma_lane_operand_words(weight_row_col, column, input_column_count);
            next_operands[batch_group].weights_of_output_column_plus_8 =
                loaded_mma_lane_operand_words(weight_row_col_plus_8, column, input_column_count);
        }
    }

    cudaGridDependencySynchronize();

#pragma unroll
    for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
        const std::uint32_t k_group = first_k_group + batch_group;
        if (k_group < end_k_group) {
            const std::uint32_t column = (k_group * Shape::k_group_input_columns) + lane_in_quad_offset;
            next_operands[batch_group].inputs_of_row =
                loaded_mma_lane_operand_words(inputs_of_row, column, input_column_count);
        }
    }

    for (std::uint32_t batch_first_k_group = first_k_group; batch_first_k_group < end_k_group;
         batch_first_k_group += Shape::k_groups_per_register_batch) {
        KGroupOperands operands[Shape::k_groups_per_register_batch];
#pragma unroll
        for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
            operands[batch_group] = next_operands[batch_group];
        }

        const std::uint32_t next_batch_first = batch_first_k_group + Shape::k_groups_per_register_batch;
        if (next_batch_first < end_k_group) {
#pragma unroll
            for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
                const std::uint32_t k_group = next_batch_first + batch_group;
                if (k_group < end_k_group) {
                    const std::uint32_t column = (k_group * Shape::k_group_input_columns) + lane_in_quad_offset;
                    next_operands[batch_group].weights_of_output_column =
                        loaded_mma_lane_operand_words(weight_row_col, column, input_column_count);
                    next_operands[batch_group].weights_of_output_column_plus_8 =
                        loaded_mma_lane_operand_words(weight_row_col_plus_8, column, input_column_count);
                    next_operands[batch_group].inputs_of_row =
                        loaded_mma_lane_operand_words(inputs_of_row, column, input_column_count);
                }
            }
        }

#pragma unroll
        for (std::uint32_t batch_group = 0; batch_group < Shape::k_groups_per_register_batch; ++batch_group) {
            if (batch_first_k_group + batch_group < end_k_group) {
                multiply_accumulate_mma_k_group<Shape>(
                    operands[batch_group].weights_of_output_column,
                    operands[batch_group].weights_of_output_column_plus_8,
                    operands[batch_group].inputs_of_row,
                    segment_accumulators[0]);
            }
        }
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

template <typename Shape>
__device__ inline void stage_chunk_of_warp_segment(
    const WeightRows<const typename Shape::StagedElement> tile_weight_rows,
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    const std::uint32_t chunk_in_segment,
    typename Shape::StagedChunkWeights& staged_weights)
{
    const std::uint32_t segment_columns = segments.k_groups_per_segment * Shape::k_group_input_columns;
    constexpr std::uint32_t staged_vector_count = Shape::columns * Shape::chunk_input_column_vectors;
    const std::uint32_t staged_segment = threadIdx.x / threads_per_warp;

    for (std::uint32_t vector_index = threadIdx.x % threads_per_warp; vector_index < staged_vector_count;
         vector_index += threads_per_warp) {
        const std::uint32_t row = vector_index / Shape::chunk_input_column_vectors;
        const std::uint32_t chunk_column = (vector_index % Shape::chunk_input_column_vectors) * Shape::vector_elements;
        const std::uint32_t segment_first_column = staged_segment * segment_columns;
        const std::uint32_t column = segment_first_column + (chunk_in_segment * Shape::chunk_input_columns) + chunk_column;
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
    const std::uint32_t segment_k_groups_from_chunk_start,
    typename Shape::Accumulators& segment_accumulators)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint32_t segment = threadIdx.x / threads_per_warp;
    const std::uint32_t quad = lane / mma_lanes_per_quad;
    const std::uint32_t lane_first_input_column = (lane % mma_lanes_per_quad) * Shape::k_group_input_columns_per_lane;

#pragma unroll
    for (std::uint32_t chunk_group = 0; chunk_group < Shape::k_groups_per_chunk; ++chunk_group) {
        if (chunk_group < segment_k_groups_from_chunk_start) {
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
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    using ChunkInputWords = typename Shape::ChunkInputWords;

    const ProjectionTile tile = mma_projection_tile_at<Shape>(tile_index, row_count.value, output_column_count.value);
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const MmaChainSegmentation segments = mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count);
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
    stage_chunk_of_warp_segment<Shape>(tile_weight_rows, tile, input_column_count, segments, 0, staging.weights[0]);
    cudaGridDependencySynchronize();
    load_chunk_inputs<Shape>(inputs_of_row, first_lane_column, input_column_count, next_inputs);

    for (std::uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
        const std::uint32_t chunk_first_k_group = first_k_group + (chunk * Shape::k_groups_per_chunk);

#pragma unroll
        for (std::uint32_t chunk_group = 0; chunk_group < Shape::k_groups_per_chunk; ++chunk_group) {
            inputs[chunk_group] = next_inputs[chunk_group];
        }

        if (chunk + 1 < chunk_count) {
            stage_chunk_of_warp_segment<Shape>(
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
        __syncwarp();
        multiply_accumulate_staged_chunk<Shape>(
            staging.weights[chunk % 2],
            inputs,
            end_k_group > chunk_first_k_group ? end_k_group - chunk_first_k_group : 0,
            segment_accumulators);
        __syncwarp();
    }

    stage_segment_sums<Shape>(staging, segment_accumulators);
    __syncthreads();
    sum_staged_segments_and_store<Shape>(staging, segments, tile, output_column_count, store);
}

struct RowGridOperandTensorMaps {
    CUtensorMap inputs;
    CUtensorMap weights;
};

template <typename Shape, std::uint32_t RowCapacity>
__device__ inline void copy_row_grid_chunk_rows(
    const CUtensorMap& tensor_map,
    cute::uint128_t (&staged_rows)[RowCapacity][Shape::staged_row_stride_vectors],
    std::uint64_t* const filled_barrier,
    const TensorMapBoxOrigin origin)
{
    copy_tensor_map_box_to_shared(&staged_rows[0][0], tensor_map, filled_barrier, origin);
}

template <typename Shape>
__device__ inline std::uint32_t row_grid_chunk_first_byte_in_row(const std::uint32_t chunk)
{
    return chunk * Shape::staged_row_stride_vectors * static_cast<std::uint32_t>(sizeof(cute::uint128_t));
}

template <typename Shape>
__device__ inline void copy_row_grid_chunk_weights(
    const RowGridOperandTensorMaps& tensor_maps,
    typename Shape::Staging& staging,
    const ProjectionTile tile,
    const std::uint32_t chunk)
{
    const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

    copy_row_grid_chunk_rows<Shape>(
        tensor_maps.weights,
        staging.chunk_buffers[buffer_index].weights,
        &staging.buffer_filled_barriers[buffer_index],
        TensorMapBoxOrigin {row_grid_chunk_first_byte_in_row<Shape>(chunk), tile.first_column});
}

template <typename Shape>
__device__ inline void copy_row_grid_chunk_inputs(
    const RowGridOperandTensorMaps& tensor_maps,
    typename Shape::Staging& staging,
    const ProjectionTile tile,
    const std::uint32_t chunk)
{
    const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

    copy_row_grid_chunk_rows<Shape>(
        tensor_maps.inputs,
        staging.chunk_buffers[buffer_index].inputs,
        &staging.buffer_filled_barriers[buffer_index],
        TensorMapBoxOrigin {row_grid_chunk_first_byte_in_row<Shape>(chunk), tile.first_row});
}

template <typename Shape, std::uint32_t ChunkBytes, typename CopyChunkWeights, typename CopyChunkInputs>
__device__ inline void stage_row_grid_chunks_by_tma(
    const std::uint32_t chunk_count,
    typename Shape::Staging& staging,
    const CopyChunkWeights copy_chunk_weights,
    const CopyChunkInputs copy_chunk_inputs)
{
    const std::uint32_t prefetched_chunk_count = lesser(Shape::chunk_buffer_count, chunk_count);

    static_assert(Shape::threads - Shape::mma_threads == row_grid_tile_tma_staging_threads);
    static_assert(multiprocessor_blocks_by_shared_memory(sizeof(typename Shape::Staging)) == 1);

    cutlass::arch::warpgroup_reg_dealloc<row_grid_tile_tma_staging_registers_per_thread>();

    if (threadIdx.x != Shape::mma_threads) {
        return;
    }

    for (std::uint32_t chunk = 0; chunk < prefetched_chunk_count; ++chunk) {
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&staging.buffer_filled_barriers[chunk], ChunkBytes);
        copy_chunk_weights(chunk);
    }

    cudaGridDependencySynchronize();

    for (std::uint32_t chunk = 0; chunk < prefetched_chunk_count; ++chunk) {
        copy_chunk_inputs(chunk);
    }

    for (std::uint32_t chunk = Shape::chunk_buffer_count; chunk < chunk_count; ++chunk) {
        const std::uint32_t buffer_index = chunk % Shape::chunk_buffer_count;

        cutlass::arch::ClusterBarrier::wait(
            &staging.buffer_released_barriers[buffer_index], ((chunk / Shape::chunk_buffer_count) - 1) % 2);
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&staging.buffer_filled_barriers[buffer_index], ChunkBytes);
        copy_chunk_weights(chunk);
        copy_chunk_inputs(chunk);
    }
}

template <typename Shape, typename AccumulateKGroup>
__device__ inline void accumulate_tma_staged_row_grid_chunks(
    const ProjectionTile tile,
    const InputColumnCount input_column_count,
    const MmaChainSegmentation segments,
    typename Shape::Staging& staging,
    typename Shape::Accumulators& sum_of_segments,
    const AccumulateKGroup accumulate_k_group)
{
    cutlass::arch::warpgroup_reg_alloc<row_grid_tile_tma_mma_registers_per_thread>();
    cudaGridDependencySynchronize();
    accumulate_staged_row_grid_chunks<Shape>(tile, input_column_count, segments, staging, sum_of_segments, accumulate_k_group);
}

template <typename Shape, typename Store>
__device__ inline void project_row_grid_mma_tile_staged_by_tma(
    const RowGridOperandTensorMaps& tensor_maps,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    static_assert(sizeof(typename Shape::ChunkStaging) % swizzled_shared_destination_alignment_bytes == 0);

    constexpr std::uint32_t chunk_bytes =
        (Shape::rows + Shape::columns) * Shape::staged_row_stride_vectors * static_cast<std::uint32_t>(sizeof(cute::uint128_t));
    const ProjectionTile tile = mma_projection_tile_at<Shape>(tile_index, row_count.value, output_column_count.value);
    typename Shape::Accumulators running_sum_of_segments;

    init_tma_staged_chunk_barriers<Shape>(staging);

    if (thread_is_in_row_grid_staging_warp<Shape>()) {
        stage_row_grid_chunks_by_tma<Shape, chunk_bytes>(
            row_grid_input_column_chunk_count<Shape>(input_column_count),
            staging,
            [&](const std::uint32_t chunk) { copy_row_grid_chunk_weights<Shape>(tensor_maps, staging, tile, chunk); },
            [&](const std::uint32_t chunk) { copy_row_grid_chunk_inputs<Shape>(tensor_maps, staging, tile, chunk); });
        return;
    }

    accumulate_tma_staged_row_grid_chunks<Shape>(
        tile,
        input_column_count,
        mma_chain_segmentation_of<Shape::k_group_input_columns>(input_column_count),
        staging,
        running_sum_of_segments,
        [&](const std::uint32_t buffer_index,
            const RowGridWarpKGroupPosition position,
            const auto tile_fills_row_capacity,
            typename Shape::Accumulators& segment_accumulators) {
            accumulate_row_grid_k_group<Shape, decltype(tile_fills_row_capacity)::value>(
                staging.chunk_buffers[buffer_index], position, RowCount {tile.row_count}, segment_accumulators);
        });
    store_row_grid_tile<Shape>(tile, output_column_count.value, running_sum_of_segments, store);
}

template <typename Shape, typename Store>
__device__ inline void project_row_grid_mma_tile(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    const ProjectionTile tile = mma_projection_tile_at<Shape>(tile_index, row_count.value, output_column_count.value);
    typename Shape::Accumulators running_sum_of_segments;

    accumulate_row_grid_tile<Shape>(input_rows, weight_rows, input_column_count, tile, staging, running_sum_of_segments);

    if (!thread_is_in_row_grid_staging_warp<Shape>()) {
        store_row_grid_tile<Shape>(tile, output_column_count.value, running_sum_of_segments, store);
    }
}

template <typename Shape, typename Store>
__device__ inline void project_mma_tile_at(
    const typename Shape::StagedElement* const input_rows,
    const WeightRows<const typename Shape::StagedElement> weight_rows,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const Store store)
{
    if constexpr (Shape::kind == MmaTileKind::Short) {
        project_short_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, tile_index, staging, store);
    } else if constexpr (Shape::kind == MmaTileKind::Tall) {
        project_tall_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, tile_index, staging, store);
    } else {
        project_row_grid_mma_tile<Shape>(
            input_rows, weight_rows, input_column_count, output_column_count, row_count, tile_index, staging, store);
    }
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
    project_mma_tile_at<Shape>(
        input_rows,
        weight_rows,
        input_column_count,
        output_column_count,
        row_count,
        projection_tile_index_of_thread_block(),
        staging,
        store);
}

using Bf16MmaShortTileShape = MmaShortTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES>;
using Bf16MmaRegisterDirectShortTileShape = MmaRegisterDirectShortTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;
using Bf16MmaTallTileShape = MmaTallTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_TALL_TILE_ROW_FRAGMENTS,
    MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;
using Bf16MmaRowGridTileShape = MmaRowGridTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS,
    row_grid_tile_staging_threads>;
using Fp8E4m3MmaShortTileShape = MmaShortTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_SHORT_TILE_CHUNK_INPUT_COLUMN_BYTES>;
using Fp8E4m3MmaTallTileShape = MmaTallTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_TALL_TILE_ROW_FRAGMENTS,
    MIST_MMA_TALL_TILE_K_GROUPS_PER_REGISTER_BATCH>;

using Bf16MmaLargeRowGridTileShapeStagedByTma = MmaRowGridTileShape<
    __nv_bfloat16,
    cute::SM80_16x8x16_F32BF16BF16F32_TN,
    MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS,
    row_grid_tile_tma_staging_threads>;
using Fp8E4m3MmaRowGridTileShapeStagedByTma = MmaRowGridTileShape<
    __nv_fp8_e4m3,
    cute::SM120_16x8x32_TN<cute::float_e4m3_t, cute::float_e4m3_t, float>,
    MIST_MMA_LARGE_ROW_GRID_TILE_ROW_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_COLUMN_FRAGMENTS_PER_WARP,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_ROWS,
    MIST_MMA_LARGE_ROW_GRID_TILE_WARPS_ALONG_OUTPUT_COLUMNS,
    MIST_MMA_ROW_GRID_TILE_CHUNK_INPUT_COLUMN_BYTES,
    MIST_MMA_BF16_AND_FP8_ROW_GRID_TILE_CHUNK_BUFFERS,
    row_grid_tile_tma_staging_threads>;

}

#endif
