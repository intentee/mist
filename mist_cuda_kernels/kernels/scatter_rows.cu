#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"

extern "C" __global__ void scatter_rows(
    const std::uint16_t* const rows,
    const mist::ColumnCount column_count,
    const std::uint32_t* const destination_row_indices,
    std::uint16_t* const destination_rows,
    const mist::DestinationRowCount destination_row_count)
{
    cudaGridDependencySynchronize();

    const std::uint32_t destination_row = destination_row_indices[blockIdx.x];

    if (destination_row >= destination_row_count.value) {
        __trap();
    }

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        destination_rows[(static_cast<std::uint64_t>(destination_row) * column_count.value) + column] =
            rows[(static_cast<std::uint64_t>(blockIdx.x) * column_count.value) + column];
    }
}
