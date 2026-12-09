#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

extern "C" __global__ void accumulate_running_absolute_maximum_of_rows(
    const __nv_bfloat16* const rows,
    const mist::ColumnCount column_count,
    unsigned int* const maximum_bits)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_maxima;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count.value;
    float row_maximum = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const float value = mist::widened(rows[row_offset + column]);

        row_maximum = fmaxf(row_maximum, isfinite(value) ? fabsf(value) : INFINITY);
    }

    const float block_maximum = mist::block_maximum(row_maximum, warp_maxima);

    if (threadIdx.x == 0) {
        atomicMax(maximum_bits, __float_as_uint(block_maximum));
    }
}
