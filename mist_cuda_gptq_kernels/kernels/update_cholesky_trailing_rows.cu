#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "cholesky_block.cuh"
#include "gptq_kernel_arguments.cuh"

namespace {

constexpr std::uint32_t tile_columns = MIST_CHOLESKY_TRAILING_TILE_COLUMNS;
constexpr std::uint32_t threads_per_tile_side = MIST_CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE;
constexpr std::uint32_t elements_per_thread_side = tile_columns / threads_per_tile_side;

}

extern "C" __global__ void update_cholesky_trailing_rows(
    float* const matrix,
    const mist::ColumnCount column_count,
    const mist::BlockStart block_start,
    const mist::BlockEnd block_end)
{
    cudaGridDependencySynchronize();

    const std::uint32_t trailing_count = column_count.value - block_end.value;
    const std::uint32_t tiles_per_side = (trailing_count + tile_columns - 1) / tile_columns;
    const std::uint32_t row_tile = blockIdx.x / tiles_per_side;
    const std::uint32_t column_tile = blockIdx.x % tiles_per_side;

    if (row_tile > column_tile) {
        return;
    }

    __shared__ float panel_row_tile[mist::cholesky_block_columns][tile_columns];
    __shared__ float panel_column_tile[mist::cholesky_block_columns][tile_columns];

    const std::uint32_t block_width = block_end.value - block_start.value;
    const std::uint32_t first_tile_row = block_end.value + (row_tile * tile_columns);
    const std::uint32_t first_tile_column = block_end.value + (column_tile * tile_columns);

    for (std::uint32_t staged = threadIdx.x; staged < block_width * tile_columns; staged += blockDim.x) {
        const std::uint32_t panel_row = block_start.value + (staged / tile_columns);
        const std::uint32_t offset = staged % tile_columns;

        panel_row_tile[staged / tile_columns][offset] = first_tile_row + offset < column_count.value
            ? matrix[mist::matrix_offset(panel_row, first_tile_row + offset, column_count.value)]
            : 0.0F;
        panel_column_tile[staged / tile_columns][offset] = first_tile_column + offset < column_count.value
            ? matrix[mist::matrix_offset(panel_row, first_tile_column + offset, column_count.value)]
            : 0.0F;
    }

    __syncthreads();

    const std::uint32_t thread_row = threadIdx.x / threads_per_tile_side;
    const std::uint32_t thread_column = threadIdx.x % threads_per_tile_side;

#pragma unroll
    for (std::uint32_t row_offset = 0; row_offset < elements_per_thread_side; ++row_offset) {
        const std::uint32_t tile_row = (thread_row * elements_per_thread_side) + row_offset;
        const std::uint32_t row = first_tile_row + tile_row;

#pragma unroll
        for (std::uint32_t column_offset = 0; column_offset < elements_per_thread_side; ++column_offset) {
            const std::uint32_t tile_column = (thread_column * elements_per_thread_side) + column_offset;
            const std::uint32_t column = first_tile_column + tile_column;

            if (row < column_count.value && column < column_count.value && column >= row) {
                float value = matrix[mist::matrix_offset(row, column, column_count.value)];

                for (std::uint32_t panel_row = 0; panel_row < block_width; ++panel_row) {
                    value = __fmaf_rn(-panel_row_tile[panel_row][tile_row], panel_column_tile[panel_row][tile_column], value);
                }

                matrix[mist::matrix_offset(row, column, column_count.value)] = value;
            }
        }
    }
}
