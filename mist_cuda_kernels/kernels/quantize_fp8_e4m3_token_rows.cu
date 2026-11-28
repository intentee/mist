#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"

extern "C" __global__ void quantize_fp8_e4m3_token_rows(
    const __nv_bfloat16* const input_rows,
    const mist::ColumnCount column_count,
    __nv_fp8_storage_t* const code_rows,
    float* const token_scales)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_maxima;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count.value;
    float absolute_maximum = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        absolute_maximum = fmaxf(absolute_maximum, fabsf(__bfloat162float(input_rows[row_offset + column])));
    }

    const float scale = fmaxf(
        __fdiv_rn(
            mist::block_maximum(absolute_maximum, warp_maxima),
            __uint_as_float(static_cast<unsigned int>(MIST_FP8_E4M3_MAX_FINITE_MAGNITUDE_BITS))),
        __uint_as_float(static_cast<unsigned int>(MIST_FP8_E4M3_TOKEN_SCALE_FLOOR_BITS)));

    if (threadIdx.x == 0) {
        token_scales[blockIdx.x] = scale;
    }

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        code_rows[row_offset + column] = __nv_cvt_float_to_fp8(
            __fdiv_rn(__bfloat162float(input_rows[row_offset + column]), scale), __NV_SATFINITE, __NV_E4M3);
    }
}
