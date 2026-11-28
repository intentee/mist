#ifndef MIST_LINEAR_DOT_CUH
#define MIST_LINEAR_DOT_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t projection_tile_chunk_input_columns = MIST_PROJECTION_TILE_CHUNK_INPUT_COLUMNS;
constexpr std::uint32_t projection_consecutive_input_columns_per_lane = projection_tile_chunk_input_columns / threads_per_warp;

static_assert(projection_tile_chunk_input_columns % threads_per_warp == 0);

__device__ inline float widened(const __nv_bfloat16 value)
{
    return __bfloat162float(value);
}

__device__ inline float widened(const float value)
{
    return value;
}

__device__ inline float widened(const __nv_fp8_e4m3 value)
{
    return static_cast<float>(value);
}

__device__ inline std::uint32_t warp_output_column()
{
    return (blockIdx.y * (blockDim.x / threads_per_warp)) + (threadIdx.x / threads_per_warp);
}

__device__ inline bool first_lane_of_warp()
{
    return threadIdx.x % threads_per_warp == 0;
}

constexpr std::uint32_t projection_rows_kernel_rows_per_group = MIST_PROJECTION_ROWS_KERNEL_ROWS_PER_GROUP;
constexpr std::uint32_t projection_rows_kernel_unpacked_unrolled_chunks = MIST_PROJECTION_ROWS_KERNEL_UNPACKED_UNROLLED_CHUNKS;
constexpr std::uint32_t projection_rows_kernel_nvfp4_unrolled_chunks = MIST_PROJECTION_ROWS_KERNEL_NVFP4_UNROLLED_CHUNKS;

using LaneColumns = float[projection_consecutive_input_columns_per_lane];
using RowGroupLaneSums = float[projection_rows_kernel_rows_per_group];

template <typename Element>
using LaneElements = Element[projection_consecutive_input_columns_per_lane];

template <typename Element>
__device__ inline bool lane_elements_aligned(const Element* const row, const InputColumnCount input_column_count)
{
    std::uintptr_t row_address = 0;

    std::memcpy(&row_address, static_cast<const void*>(&row), sizeof(row_address));

    return row_address % sizeof(LaneElements<Element>) == 0
        && input_column_count.value % projection_consecutive_input_columns_per_lane == 0;
}

template <typename Element>
__device__ inline void fetch_aligned_lane_elements(
    const Element* const row,
    const std::uint32_t first_column,
    LaneElements<Element>& elements)
{
    std::memcpy(
        &elements,
        __builtin_assume_aligned(row + first_column, sizeof(LaneElements<Element>)),
        sizeof(LaneElements<Element>));
}

template <typename Element>
__device__ inline void widen_lane_elements(const LaneElements<Element>& elements, LaneColumns& columns)
{
#pragma unroll
    for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane; ++lane_column) {
        columns[lane_column] = widened(elements[lane_column]);
    }
}

template <typename Element>
struct ElementWeightRow {
    using LaneChunk = LaneElements<Element>;

    static constexpr std::uint32_t unrolled_chunks = projection_rows_kernel_unpacked_unrolled_chunks;

    const Element* elements;
};

struct Nvfp4LaneChunk {
    std::uint16_t packed_columns;
    std::uint8_t block_scale;
};

struct Nvfp4WeightRow {
    using LaneChunk = Nvfp4LaneChunk;

    static constexpr std::uint32_t unrolled_chunks = projection_rows_kernel_nvfp4_unrolled_chunks;

    const std::uint8_t* packed;
    const std::uint8_t* block_scales;
    float global_scale;
};

template <typename Element>
__device__ inline bool admits_aligned_lane_columns(
    const ElementWeightRow<Element>& weight_row,
    const InputColumnCount input_column_count)
{
    return lane_elements_aligned(weight_row.elements, input_column_count);
}

__device__ inline bool admits_aligned_lane_columns(
    const Nvfp4WeightRow& weight_row,
    const InputColumnCount /*input_column_count*/)
{
    std::uintptr_t packed_address = 0;

    std::memcpy(&packed_address, static_cast<const void*>(&weight_row.packed), sizeof(packed_address));

    return packed_address % sizeof(std::uint16_t) == 0;
}

template <typename Element>
__device__ inline void fetch_lane_chunk(
    const ElementWeightRow<Element>& weight_row,
    const std::uint32_t first_column,
    LaneElements<Element>& lane_chunk)
{
    fetch_aligned_lane_elements(weight_row.elements, first_column, lane_chunk);
}

__device__ inline void fetch_lane_chunk(
    const Nvfp4WeightRow& weight_row,
    const std::uint32_t first_column,
    Nvfp4LaneChunk& lane_chunk)
{
    static_assert(nvfp4_elements_per_block % projection_consecutive_input_columns_per_lane == 0);
    static_assert(projection_consecutive_input_columns_per_lane == sizeof(std::uint16_t) * nvfp4_elements_per_packed_byte);

    std::memcpy(
        &lane_chunk.packed_columns,
        __builtin_assume_aligned(
            weight_row.packed + (first_column / nvfp4_elements_per_packed_byte), sizeof(std::uint16_t)),
        sizeof(std::uint16_t));
    lane_chunk.block_scale = weight_row.block_scales[first_column / nvfp4_elements_per_block];
}

template <typename Element>
__device__ inline void decode_lane_chunk(
    const ElementWeightRow<Element>& /*weight_row*/,
    const LaneElements<Element>& lane_chunk,
    LaneColumns& columns)
{
    widen_lane_elements(lane_chunk, columns);
}

__device__ inline void decode_lane_chunk(
    const Nvfp4WeightRow& weight_row,
    const Nvfp4LaneChunk& lane_chunk,
    LaneColumns& columns)
{
    const float block_multiplier = nvfp4_block_multiplier(lane_chunk.block_scale, weight_row.global_scale);

#pragma unroll
    for (std::uint32_t byte_in_lane = 0;
         byte_in_lane < projection_consecutive_input_columns_per_lane / nvfp4_elements_per_packed_byte;
         ++byte_in_lane) {
        DequantizedPairWeights pair_weights;

        dequantize_e2m1_pair_to_bf16(
            decode_e2m1_pair(static_cast<__nv_fp4x2_storage_t>(
                static_cast<std::uint32_t>(lane_chunk.packed_columns)
                >> (byte_in_lane * nvfp4_elements_per_packed_byte * nvfp4_nibble_bits))),
            block_multiplier,
            pair_weights);

#pragma unroll
        for (std::uint32_t element_in_byte = 0; element_in_byte < nvfp4_elements_per_packed_byte; ++element_in_byte) {
            columns[(byte_in_lane * nvfp4_elements_per_packed_byte) + element_in_byte] = pair_weights[element_in_byte];
        }
    }
}

template <typename Element>
__device__ inline float weight_column(const ElementWeightRow<Element>& weight_row, const std::uint32_t input_column)
{
    return widened(weight_row.elements[input_column]);
}

__device__ inline float weight_column(const Nvfp4WeightRow& weight_row, const std::uint32_t input_column)
{
    DequantizedPairWeights pair_weights;

    dequantize_e2m1_pair_to_bf16(
        decode_e2m1_pair(weight_row.packed[input_column / nvfp4_elements_per_packed_byte]),
        nvfp4_block_multiplier(weight_row.block_scales[input_column / nvfp4_elements_per_block], weight_row.global_scale),
        pair_weights);

    return pair_weights[input_column % nvfp4_elements_per_packed_byte];
}

template <typename Input>
struct ProjectionRowGroup {
    const Input* first_row;
    RowCount row_count;
    InputColumnCount input_column_count;
};

template <typename Input>
__device__ inline const Input* row_group_input_row(const ProjectionRowGroup<Input>& row_group, const std::uint32_t group_row)
{
    return row_group.first_row + (static_cast<std::uint64_t>(group_row) * row_group.input_column_count.value);
}

__device__ inline std::uint32_t lane_first_input_column()
{
    return (threadIdx.x % threads_per_warp) * projection_consecutive_input_columns_per_lane;
}

template <std::uint32_t ChunkCount, typename Input, typename WeightRow>
__device__ inline void accumulate_chunk_batch(
    const ProjectionRowGroup<Input>& row_group,
    const WeightRow& weight_row,
    const std::uint32_t first_chunk,
    RowGroupLaneSums& lane_sums)
{
    typename WeightRow::LaneChunk weight_chunks[ChunkCount];
    LaneColumns weights[ChunkCount];

#pragma unroll
    for (std::uint32_t unrolled = 0; unrolled < ChunkCount; ++unrolled) {
        fetch_lane_chunk(
            weight_row,
            ((first_chunk + unrolled) * projection_tile_chunk_input_columns) + lane_first_input_column(),
            weight_chunks[unrolled]);
    }

#pragma unroll
    for (std::uint32_t unrolled = 0; unrolled < ChunkCount; ++unrolled) {
        decode_lane_chunk(weight_row, weight_chunks[unrolled], weights[unrolled]);
    }

#pragma unroll
    for (std::uint32_t group_row = 0; group_row < projection_rows_kernel_rows_per_group; ++group_row) {
        if (group_row < row_group.row_count.value) {
            const Input* const input_row = row_group_input_row(row_group, group_row);
            LaneElements<Input> input_chunks[ChunkCount];
            LaneColumns inputs[ChunkCount];

#pragma unroll
            for (std::uint32_t unrolled = 0; unrolled < ChunkCount; ++unrolled) {
                fetch_aligned_lane_elements(
                    input_row,
                    ((first_chunk + unrolled) * projection_tile_chunk_input_columns) + lane_first_input_column(),
                    input_chunks[unrolled]);
            }

#pragma unroll
            for (std::uint32_t unrolled = 0; unrolled < ChunkCount; ++unrolled) {
                widen_lane_elements(input_chunks[unrolled], inputs[unrolled]);
            }

#pragma unroll
            for (std::uint32_t unrolled = 0; unrolled < ChunkCount; ++unrolled) {
#pragma unroll
                for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane;
                     ++lane_column) {
                    lane_sums[group_row] =
                        __fmaf_rn(inputs[unrolled][lane_column], weights[unrolled][lane_column], lane_sums[group_row]);
                }
            }
        }
    }
}

template <std::uint32_t ChunkCount, typename Input, typename WeightRow>
__device__ inline std::uint32_t accumulate_whole_chunks_in_batches(
    const ProjectionRowGroup<Input>& row_group,
    const WeightRow& weight_row,
    const std::uint32_t first_chunk,
    RowGroupLaneSums& lane_sums)
{
    const std::uint32_t whole_chunk_count = row_group.input_column_count.value / projection_tile_chunk_input_columns;
    std::uint32_t chunk = first_chunk;

    for (; chunk + ChunkCount <= whole_chunk_count; chunk += ChunkCount) {
        accumulate_chunk_batch<ChunkCount>(row_group, weight_row, chunk, lane_sums);
    }

    if constexpr (ChunkCount > 1) {
        return accumulate_whole_chunks_in_batches<ChunkCount / 2>(row_group, weight_row, chunk, lane_sums);
    }

    return chunk;
}

template <typename Input, typename WeightRow>
__device__ inline void accumulate_lane_columns(
    const ProjectionRowGroup<Input>& row_group,
    const WeightRow& weight_row,
    const std::uint32_t first_input_column,
    RowGroupLaneSums& lane_sums)
{
#pragma unroll
    for (std::uint32_t group_row = 0; group_row < projection_rows_kernel_rows_per_group; ++group_row) {
        if (group_row < row_group.row_count.value) {
#pragma unroll
            for (std::uint32_t lane_column = 0; lane_column < projection_consecutive_input_columns_per_lane;
                 ++lane_column) {
                const std::uint32_t input_column = first_input_column + lane_column;

                if (input_column < row_group.input_column_count.value) {
                    lane_sums[group_row] = __fmaf_rn(
                        widened(row_group_input_row(row_group, group_row)[input_column]),
                        weight_column(weight_row, input_column),
                        lane_sums[group_row]);
                }
            }
        }
    }
}

template <typename Input, typename WeightRow>
__device__ inline void accumulate_row_group_lane_sums(
    const ProjectionRowGroup<Input>& row_group,
    const WeightRow& weight_row,
    RowGroupLaneSums& lane_sums)
{
    const bool unrolls_chunks = lane_elements_aligned(row_group.first_row, row_group.input_column_count)
        && admits_aligned_lane_columns(weight_row, row_group.input_column_count);
    std::uint32_t chunk = 0;

    if (unrolls_chunks) {
        chunk = accumulate_whole_chunks_in_batches<WeightRow::unrolled_chunks>(row_group, weight_row, 0, lane_sums);
    }

    for (std::uint32_t first_input_column = (chunk * projection_tile_chunk_input_columns) + lane_first_input_column();
         first_input_column < row_group.input_column_count.value;
         first_input_column += projection_tile_chunk_input_columns) {
        accumulate_lane_columns(row_group, weight_row, first_input_column, lane_sums);
    }
}

template <typename Input>
__device__ inline ProjectionRowGroup<Input> projection_row_group(
    const Input* const input_rows,
    const std::uint32_t first_row,
    const RowCount row_count,
    const InputColumnCount input_column_count)
{
    const std::uint32_t remaining_row_count = row_count.value - first_row;

    return ProjectionRowGroup<Input> {
        input_rows + (static_cast<std::uint64_t>(first_row) * input_column_count.value),
        RowCount {
            remaining_row_count < projection_rows_kernel_rows_per_group ? remaining_row_count
                                                                     : projection_rows_kernel_rows_per_group},
        input_column_count,
    };
}

template <typename Input, typename WeightRow, typename StoreRowSum>
__device__ inline void project_row_group(
    const ProjectionRowGroup<Input>& row_group,
    const WeightRow& weight_row,
    const StoreRowSum& store_group_row_sum)
{
    RowGroupLaneSums lane_sums {};

    accumulate_row_group_lane_sums(row_group, weight_row, lane_sums);

#pragma unroll
    for (std::uint32_t group_row = 0; group_row < projection_rows_kernel_rows_per_group; ++group_row) {
        const float sum = warp_sum(lane_sums[group_row]);

        if (group_row < row_group.row_count.value && first_lane_of_warp()) {
            store_group_row_sum(group_row, sum);
        }
    }
}

template <typename Input, typename WeightRow, typename StoreRowSum>
__device__ inline void project_rows(
    const Input* const input_rows,
    const WeightRow& weight_row,
    const InputColumnCount input_column_count,
    const RowCount row_count,
    const StoreRowSum& store_row_sum)
{
    for (std::uint32_t first_row = blockIdx.x * projection_rows_kernel_rows_per_group; first_row < row_count.value;
         first_row += gridDim.x * projection_rows_kernel_rows_per_group) {
        project_row_group(
            projection_row_group(input_rows, first_row, row_count, input_column_count),
            weight_row,
            [&](const std::uint32_t group_row, const float sum) { store_row_sum(first_row + group_row, sum); });
    }
}

}

#endif
