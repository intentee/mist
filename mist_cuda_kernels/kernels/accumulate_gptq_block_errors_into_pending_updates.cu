#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"

namespace {

constexpr std::uint32_t tile_side = MIST_GPTQ_PENDING_UPDATE_TILE_SIDE;
constexpr std::uint32_t staged_block_positions = MIST_GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS;
constexpr std::uint32_t threads_per_tile_side = MIST_GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE;
constexpr std::uint32_t elements_per_thread_side = tile_side / threads_per_tile_side;

struct PendingUpdateTile {
    std::uint32_t first_position;
    std::uint32_t first_row;
    std::uint32_t thread_position;
    std::uint32_t thread_row;
    mist::BlockStart block_start;
    mist::RowCount row_count;
};

struct StagedBlockSpan {
    std::uint32_t first_block_position;
    std::uint32_t staged_count;
};

struct StagedBlock {
    float factor[tile_side][staged_block_positions];
    float unswept_weights_and_swept_errors[staged_block_positions][tile_side];
};

using ThreadSums = float[elements_per_thread_side][elements_per_thread_side];

struct ThreadElement {
    std::uint32_t position;
    std::uint32_t row;
};

struct PendingUpdateElement {
    bool held;
    std::uint64_t offset;
};

__device__ PendingUpdateElement pending_update_element(const PendingUpdateTile& tile, const ThreadElement element)
{
    const std::uint32_t global_position =
        tile.first_position + (tile.thread_position * elements_per_thread_side) + element.position;
    const std::uint32_t global_row = tile.first_row + (tile.thread_row * elements_per_thread_side) + element.row;

    return PendingUpdateElement {
        global_position < tile.block_start.value && global_row < tile.row_count.value,
        (static_cast<std::uint64_t>(global_position) * tile.row_count.value) + global_row};
}

__device__ void load_pending_updates(const PendingUpdateTile& tile, const float* const pending_updates, ThreadSums& sums)
{
#pragma unroll
    for (std::uint32_t position = 0; position < elements_per_thread_side; ++position) {
#pragma unroll
        for (std::uint32_t row = 0; row < elements_per_thread_side; ++row) {
            const PendingUpdateElement element = pending_update_element(tile, ThreadElement {position, row});

            sums[position][row] = element.held ? pending_updates[element.offset] : 0.0F;
        }
    }
}

__device__ void stage_block(
    const float* const hessian_upper_cholesky_factor,
    const mist::ColumnCount column_count,
    const float* const unswept_weights_and_swept_errors,
    const PendingUpdateTile& tile,
    const StagedBlockSpan& span,
    StagedBlock& staged)
{
    for (std::uint32_t staged_element = threadIdx.x; staged_element < tile_side * staged_block_positions;
         staged_element += blockDim.x) {
        const std::uint32_t tile_offset = staged_element / staged_block_positions;
        const std::uint32_t block_offset = staged_element % staged_block_positions;
        const std::uint32_t position = tile.first_position + tile_offset;
        const std::uint32_t row = tile.first_row + tile_offset;
        const bool staged_position = block_offset < span.staged_count;

        staged.factor[tile_offset][block_offset] = staged_position && position < tile.block_start.value
            ? hessian_upper_cholesky_factor
                  [(static_cast<std::uint64_t>(position) * column_count.value) + span.first_block_position
                   + block_offset]
            : 0.0F;
        staged.unswept_weights_and_swept_errors[block_offset][tile_offset] = staged_position && row < tile.row_count.value
            ? unswept_weights_and_swept_errors
                  [(static_cast<std::uint64_t>(span.first_block_position + block_offset) * tile.row_count.value)
                   + row]
            : 0.0F;
    }
}

__device__ void accumulate_staged_block(
    const StagedBlock& staged,
    const StagedBlockSpan& span,
    const PendingUpdateTile& tile,
    ThreadSums& sums)
{
    for (std::uint32_t block_offset = 0; block_offset < span.staged_count; ++block_offset) {
#pragma unroll
        for (std::uint32_t position = 0; position < elements_per_thread_side; ++position) {
            const float factor_value =
                staged.factor[(tile.thread_position * elements_per_thread_side) + position][block_offset];

#pragma unroll
            for (std::uint32_t row = 0; row < elements_per_thread_side; ++row) {
                sums[position][row] = __fmaf_rn(
                    factor_value,
                    staged.unswept_weights_and_swept_errors[block_offset][(tile.thread_row * elements_per_thread_side) + row],
                    sums[position][row]);
            }
        }
    }
}

__device__ void store_pending_updates(const ThreadSums& sums, const PendingUpdateTile& tile, float* const pending_updates)
{
#pragma unroll
    for (std::uint32_t position = 0; position < elements_per_thread_side; ++position) {
#pragma unroll
        for (std::uint32_t row = 0; row < elements_per_thread_side; ++row) {
            const PendingUpdateElement element = pending_update_element(tile, ThreadElement {position, row});

            if (element.held) {
                pending_updates[element.offset] = sums[position][row];
            }
        }
    }
}

}

extern "C" __global__ void accumulate_gptq_block_errors_into_pending_updates(
    const float* const hessian_upper_cholesky_factor,
    const mist::ColumnCount column_count,
    const mist::RowCount row_count,
    const mist::BlockStart block_start,
    const mist::BlockEnd block_end,
    const float* const unswept_weights_and_swept_errors,
    float* const pending_updates)
{
    cudaGridDependencySynchronize();

    __shared__ StagedBlock staged;

    const std::uint32_t row_tiles = (row_count.value + tile_side - 1) / tile_side;
    const PendingUpdateTile tile {
        (blockIdx.x / row_tiles) * tile_side,
        (blockIdx.x % row_tiles) * tile_side,
        threadIdx.x / threads_per_tile_side,
        threadIdx.x % threads_per_tile_side,
        block_start,
        row_count};
    ThreadSums sums;

    load_pending_updates(tile, pending_updates, sums);

    for (std::uint32_t first_block_position = block_start.value; first_block_position < block_end.value;
         first_block_position += staged_block_positions) {
        const std::uint32_t remaining = block_end.value - first_block_position;
        const StagedBlockSpan span {
            first_block_position, remaining < staged_block_positions ? remaining : staged_block_positions};

        stage_block(hessian_upper_cholesky_factor, column_count, unswept_weights_and_swept_errors, tile, span, staged);

        __syncthreads();

        accumulate_staged_block(staged, span, tile, sums);

        __syncthreads();
    }

    store_pending_updates(sums, tile, pending_updates);
}
