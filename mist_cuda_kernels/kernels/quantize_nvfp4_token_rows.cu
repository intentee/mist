#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <device_types.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "widening.cuh"

namespace {

using BlockInputs = __nv_bfloat16[mist::nvfp4_elements_per_block];
using PackedBlockCodes = std::uint8_t[mist::nvfp4_elements_per_block / mist::nvfp4_elements_per_packed_byte];

__device__ float block_absolute_maximum(const BlockInputs& inputs)
{
    float absolute_maximum = 0.0F;

#pragma unroll
    for (const __nv_bfloat16 input : inputs) {
        absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(input)));
    }

    return absolute_maximum;
}

__device__ float element_scale_of(const __nv_fp8_e4m3 block_scale, const mist::Nvfp4InputGlobalScale input_global_scale)
{
    const auto block_scale_value = static_cast<float>(block_scale);

    return block_scale_value == 0.0F
        ? 0.0F
        : __frcp_rn(__fmul_rn(block_scale_value, input_global_scale.reciprocal_global_scale));
}

}

extern "C" __global__ void quantize_nvfp4_token_rows(
    const __nv_bfloat16* const input_rows,
    const mist::RowCount row_count,
    const mist::ColumnCount column_count,
    const mist::Nvfp4InputGlobalScale* const input_global_scale,
    std::uint8_t* const packed_code_rows,
    __nv_fp8_e4m3* const block_scale_rows)
{
    cudaGridDependencySynchronize();

    const std::uint64_t block_count =
        static_cast<std::uint64_t>(row_count.value) * (column_count.value / mist::nvfp4_elements_per_block);
    const std::uint64_t block = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (block >= block_count) {
        return;
    }

    const mist::Nvfp4InputGlobalScale scales = *input_global_scale;
    BlockInputs inputs;

    std::memcpy(
        &inputs,
        __builtin_assume_aligned(input_rows + (block * mist::nvfp4_elements_per_block), sizeof(uint4)),
        sizeof(BlockInputs));

    const __nv_fp8_e4m3 block_scale(__fmul_rn(
        __fmul_rn(
            block_absolute_maximum(inputs),
            __uint_as_float(static_cast<unsigned int>(MIST_NVFP4_RECIPROCAL_OF_LARGEST_E2M1_MAGNITUDE_F32_BITS))),
        scales.global_scale));
    const float element_scale = element_scale_of(block_scale, scales);
    PackedBlockCodes packed_codes;

#pragma unroll
    for (std::size_t pair = 0; pair < mist::nvfp4_elements_per_block / mist::nvfp4_elements_per_packed_byte; ++pair) {
        packed_codes[pair] = __nv_cvt_float2_to_fp4x2(
            make_float2(
                __fmul_rn(mist::widened(inputs[2 * pair]), element_scale),
                __fmul_rn(mist::widened(inputs[(2 * pair) + 1]), element_scale)),
            __NV_E2M1,
            cudaRoundNearest);
    }

    std::memcpy(
        __builtin_assume_aligned(packed_code_rows + (block * sizeof(PackedBlockCodes)), sizeof(PackedBlockCodes)),
        &packed_codes,
        sizeof(PackedBlockCodes));
    block_scale_rows[block] = block_scale;
}
