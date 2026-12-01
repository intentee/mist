#ifndef MIST_NVFP4_BLOCK_QUANTIZATION_CUH
#define MIST_NVFP4_BLOCK_QUANTIZATION_CUH

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <device_types.h>
#include <vector_functions.h>
#include <vector_types.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace mist {

using Nvfp4BlockInputs = __nv_bfloat16[nvfp4_elements_per_block];
using Nvfp4PackedBlockCodes = std::uint8_t[nvfp4_elements_per_block / nvfp4_elements_per_packed_byte];

__device__ inline float nvfp4_block_absolute_maximum(const Nvfp4BlockInputs& inputs)
{
    float absolute_maximum = 0.0F;

#pragma unroll
    for (const __nv_bfloat16 input : inputs) {
        absolute_maximum = fmaxf(absolute_maximum, fabsf(widened(input)));
    }

    return absolute_maximum;
}

__device__ inline __nv_fp8_e4m3 nvfp4_block_scale(const float block_absolute_maximum, const Nvfp4InputGlobalScale input_global_scale)
{
    return __nv_fp8_e4m3(__fmul_rn(
        __fmul_rn(
            block_absolute_maximum,
            __uint_as_float(static_cast<unsigned int>(MIST_NVFP4_RECIPROCAL_OF_LARGEST_E2M1_MAGNITUDE_F32_BITS))),
        input_global_scale.global_scale));
}

__device__ inline float nvfp4_element_quantization_factor(
    const __nv_fp8_e4m3 block_scale,
    const Nvfp4InputGlobalScale input_global_scale)
{
    const auto block_scale_value = static_cast<float>(block_scale);

    return block_scale_value == 0.0F
        ? 0.0F
        : __frcp_rn(__fmul_rn(block_scale_value, input_global_scale.reciprocal_global_scale));
}

__device__ inline void quantize_nvfp4_block_values(
    const Nvfp4BlockInputs& inputs,
    const Nvfp4InputGlobalScale input_global_scale,
    std::uint8_t* const packed_block_codes,
    __nv_fp8_e4m3& block_scale_code)
{
    const __nv_fp8_e4m3 block_scale = nvfp4_block_scale(nvfp4_block_absolute_maximum(inputs), input_global_scale);
    const float element_quantization_factor = nvfp4_element_quantization_factor(block_scale, input_global_scale);
    Nvfp4PackedBlockCodes packed_codes;

#pragma unroll
    for (std::size_t pair = 0; pair < nvfp4_elements_per_block / nvfp4_elements_per_packed_byte; ++pair) {
        packed_codes[pair] = __nv_cvt_float2_to_fp4x2(
            make_float2(
                __fmul_rn(widened(inputs[2 * pair]), element_quantization_factor),
                __fmul_rn(widened(inputs[(2 * pair) + 1]), element_quantization_factor)),
            __NV_E2M1,
            cudaRoundNearest);
    }

    std::memcpy(
        __builtin_assume_aligned(packed_block_codes, sizeof(Nvfp4PackedBlockCodes)),
        &packed_codes,
        sizeof(Nvfp4PackedBlockCodes));
    block_scale_code = block_scale;
}

__device__ inline void quantize_nvfp4_block(
    const __nv_bfloat16* const block_inputs,
    const Nvfp4InputGlobalScale input_global_scale,
    std::uint8_t* const packed_block_codes,
    __nv_fp8_e4m3& block_scale_code)
{
    Nvfp4BlockInputs inputs;

    std::memcpy(&inputs, __builtin_assume_aligned(block_inputs, sizeof(uint4)), sizeof(Nvfp4BlockInputs));
    quantize_nvfp4_block_values(inputs, input_global_scale, packed_block_codes, block_scale_code);
}

__device__ inline float nvfp4_block_absolute_maximum_of_half_warp(const float lane_value)
{
    float absolute_maximum = fmaxf(0.0F, fabsf(lane_value));

#pragma unroll
    for (int lane_offset = static_cast<int>(nvfp4_elements_per_block / 2); lane_offset > 0; lane_offset /= 2) {
        absolute_maximum = fmaxf(absolute_maximum, __shfl_xor_sync(full_warp_mask, absolute_maximum, lane_offset));
    }

    return absolute_maximum;
}

}

#endif
