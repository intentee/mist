#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "cholesky_block.cuh"
#include "gptq_kernel_arguments.cuh"

extern "C" __global__ void solve_cholesky_panel(
    float* const matrix,
    const mist::ColumnCount column_count,
    const mist::BlockStart block_start,
    const mist::BlockEnd block_end)
{
    cudaGridDependencySynchronize();

    __shared__ float diagonal_block[mist::cholesky_block_columns][mist::cholesky_block_columns];

    const std::uint32_t block_width = block_end.value - block_start.value;

    for (std::uint32_t staged = threadIdx.x; staged < block_width * block_width; staged += blockDim.x) {
        diagonal_block[staged / block_width][staged % block_width] = matrix[mist::matrix_offset(
            block_start.value + (staged / block_width), block_start.value + (staged % block_width), column_count.value)];
    }

    __syncthreads();

    const std::uint32_t column = block_end.value + (blockIdx.x * blockDim.x) + threadIdx.x;

    if (column >= column_count.value) {
        return;
    }

    float solved[mist::cholesky_block_columns];

    for (std::uint32_t row_in_block = 0; row_in_block < block_width; ++row_in_block) {
        float value = matrix[mist::matrix_offset(block_start.value + row_in_block, column, column_count.value)];

        for (std::uint32_t earlier_row = 0; earlier_row < row_in_block; ++earlier_row) {
            value = __fmaf_rn(-diagonal_block[earlier_row][row_in_block], solved[earlier_row], value);
        }

        solved[row_in_block] = __fdiv_rn(value, diagonal_block[row_in_block][row_in_block]);
        matrix[mist::matrix_offset(block_start.value + row_in_block, column, column_count.value)] =
            solved[row_in_block];
    }
}
