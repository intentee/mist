#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "fp8_e4m3_token_quantization.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

extern "C" __global__ void quantize_fp8_e4m3_token_rows(
    const __nv_bfloat16* const input_rows,
    const mist::ColumnCount column_count,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_maxima;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count.value;
    float absolute_maximum = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(input_rows[row_offset + column])));
    }

    const float scale = mist::fp8_e4m3_token_scale(mist::block_maximum(absolute_maximum, warp_maxima));

    if (threadIdx.x == 0) {
        token_scales[blockIdx.x] = scale;
    }

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        code_rows[row_offset + column] = mist::fp8_e4m3_token_code(mist::widened(input_rows[row_offset + column]), scale);
    }
}
