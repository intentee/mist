#include <cstdint>

#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>

#include "cholesky_block.cuh"
#include "gptq_kernel_arguments.cuh"

extern "C" __global__ void factor_cholesky_diagonal_block(
    float* const matrix,
    const mist::ColumnCount column_count,
    const mist::BlockStart block_start,
    const mist::BlockEnd block_end,
    unsigned int* const failed_pivot_row)
{
    cudaGridDependencySynchronize();

    __shared__ float row_values[mist::cholesky_block_columns];
    __shared__ float pivot_factor;
    __shared__ bool pivot_failed;

    const std::uint32_t block_width = block_end.value - block_start.value;
    const std::uint32_t column = block_start.value + threadIdx.x;

    if (threadIdx.x == 0) {
        pivot_failed = false;
    }

    __syncthreads();

    for (std::uint32_t row_in_block = 0; row_in_block < block_width; ++row_in_block) {
        const std::uint32_t diagonal = block_start.value + row_in_block;

        if (threadIdx.x >= row_in_block && threadIdx.x < block_width) {
            float value = matrix[mist::matrix_offset(diagonal, column, column_count.value)];

            for (std::uint32_t earlier_row = block_start.value; earlier_row < diagonal; ++earlier_row) {
                value = __fmaf_rn(
                    -matrix[mist::matrix_offset(earlier_row, diagonal, column_count.value)],
                    matrix[mist::matrix_offset(earlier_row, column, column_count.value)],
                    value);
            }

            row_values[threadIdx.x] = value;
        }

        __syncthreads();

        if (threadIdx.x == row_in_block) {
            const float pivot = row_values[row_in_block];

            if (!(pivot > 0.0F)) {
                pivot_failed = true;
                atomicMin(failed_pivot_row, diagonal);
            } else {
                pivot_factor = __fsqrt_rn(pivot);
                matrix[mist::matrix_offset(diagonal, diagonal, column_count.value)] = pivot_factor;
            }
        }

        __syncthreads();

        if (pivot_failed) {
            return;
        }

        if (threadIdx.x > row_in_block && threadIdx.x < block_width) {
            matrix[mist::matrix_offset(diagonal, column, column_count.value)] =
                __fdiv_rn(row_values[threadIdx.x], pivot_factor);
        }

        __syncthreads();
    }
}
