#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t tile_columns = MIST_GRAM_TILE_COLUMNS;
constexpr std::uint32_t staged_rows = MIST_GRAM_STAGED_ROWS;
constexpr std::uint32_t threads_per_tile_side = MIST_GRAM_THREADS_PER_TILE_SIDE;
constexpr std::uint32_t elements_per_thread_side = tile_columns / threads_per_tile_side;

struct GramTile {
    std::uint32_t row_tile;
    std::uint32_t column_tile;
    std::uint32_t thread_row;
    std::uint32_t thread_column;
};

struct StagedTokens {
    float row_tile[staged_rows][tile_columns];
    float column_tile[staged_rows][tile_columns];
};

using ThreadSums = float[elements_per_thread_side][elements_per_thread_side];

__device__ void stage_tokens(
    const __nv_bfloat16* const rows,
    const mist::RowCount row_count,
    const mist::ColumnCount column_count,
    const std::uint32_t first_token,
    const GramTile& tile,
    StagedTokens& staged)
{
    const std::uint64_t row_tile_start = static_cast<std::uint64_t>(tile.row_tile) * tile_columns;
    const std::uint64_t column_tile_start = static_cast<std::uint64_t>(tile.column_tile) * tile_columns;

    for (std::uint32_t staged_element = threadIdx.x; staged_element < staged_rows * tile_columns;
         staged_element += blockDim.x) {
        const std::uint32_t token = first_token + (staged_element / tile_columns);
        const std::uint32_t offset = staged_element % tile_columns;
        const bool present = token < row_count.value;
        const std::uint64_t token_row = static_cast<std::uint64_t>(token) * column_count.value;

        staged.row_tile[staged_element / tile_columns][offset] =
            present ? mist::widened(rows[token_row + row_tile_start + offset]) : 0.0F;
        staged.column_tile[staged_element / tile_columns][offset] =
            present ? mist::widened(rows[token_row + column_tile_start + offset]) : 0.0F;
    }
}

__device__ void accumulate_staged_tokens(
    const StagedTokens& staged,
    const std::uint32_t staged_token_count,
    const GramTile& tile,
    ThreadSums& sums)
{
    for (std::uint32_t token = 0; token < staged_token_count; ++token) {
#pragma unroll
        for (std::uint32_t row = 0; row < elements_per_thread_side; ++row) {
            const float row_value = staged.row_tile[token][(tile.thread_row * elements_per_thread_side) + row];

#pragma unroll
            for (std::uint32_t column = 0; column < elements_per_thread_side; ++column) {
                sums[row][column] = __fmaf_rn(
                    row_value,
                    staged.column_tile[token][(tile.thread_column * elements_per_thread_side) + column],
                    sums[row][column]);
            }
        }
    }
}

__device__ void add_to_gram(
    const ThreadSums& sums,
    const GramTile& tile,
    const mist::ColumnCount column_count,
    double* const gram)
{
    const std::uint32_t first_row = (tile.row_tile * tile_columns) + (tile.thread_row * elements_per_thread_side);
    const std::uint32_t first_column =
        (tile.column_tile * tile_columns) + (tile.thread_column * elements_per_thread_side);

#pragma unroll
    for (std::uint32_t row = 0; row < elements_per_thread_side; ++row) {
#pragma unroll
        for (std::uint32_t column = 0; column < elements_per_thread_side; ++column) {
            const std::uint64_t gram_offset =
                (static_cast<std::uint64_t>(first_row + row) * column_count.value) + first_column + column;

            gram[gram_offset] = __dadd_rn(gram[gram_offset], static_cast<double>(sums[row][column]));
        }
    }
}

}

extern "C" __global__ void accumulate_upper_triangle_of_column_gram(
    const __nv_bfloat16* const rows,
    const mist::RowCount row_count,
    const mist::ColumnCount column_count,
    double* const gram)
{
    cudaGridDependencySynchronize();

    const std::uint32_t tiles_per_side = column_count.value / tile_columns;
    const GramTile tile {
        blockIdx.x / tiles_per_side,
        blockIdx.x % tiles_per_side,
        threadIdx.x / threads_per_tile_side,
        threadIdx.x % threads_per_tile_side};

    if (tile.row_tile > tile.column_tile) {
        return;
    }

    __shared__ StagedTokens staged;
    ThreadSums sums = {};

    for (std::uint32_t first_token = 0; first_token < row_count.value; first_token += staged_rows) {
        stage_tokens(rows, row_count, column_count, first_token, tile, staged);

        __syncthreads();

        const std::uint32_t staged_token_count =
            row_count.value - first_token < staged_rows ? row_count.value - first_token : staged_rows;

        accumulate_staged_tokens(staged, staged_token_count, tile, sums);

        __syncthreads();
    }

    add_to_gram(sums, tile, column_count, gram);
}
