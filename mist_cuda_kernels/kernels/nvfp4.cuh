#ifndef MIST_NVFP4_CUH
#define MIST_NVFP4_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace mist {

constexpr std::uint32_t nvfp4_elements_per_packed_byte = 2;
constexpr std::uint32_t nvfp4_elements_per_block = 16;
constexpr std::uint32_t nvfp4_sign_bit = 0x8U;
constexpr std::uint32_t nvfp4_nibble_bits = 4;
constexpr std::uint32_t nvfp4_low_nibble_mask = 0xFU;
constexpr std::uint32_t e2m1_fp16_high_bytes_of_codes_0_to_3 = 0x3E3C3800U;
constexpr std::uint32_t e2m1_fp16_high_bytes_of_codes_4_to_7 = 0x46444240U;
constexpr std::uint32_t low_nibble_selector_shift = 4;
constexpr std::uint32_t high_nibble_selector_shift = 12;
constexpr std::uint32_t low_nibble_sign_shift = 12;
constexpr std::uint32_t high_nibble_sign_shift = 28;
constexpr std::uint32_t fp16_bit_count = 16;
constexpr std::uint32_t low_fp16_mask = 0xFFFFU;

using Nvfp4PairWeights = float[nvfp4_elements_per_packed_byte];

__device__ inline float e4m3_value(const std::uint8_t code)
{
    __nv_fp8_e4m3 value {};

    value.__x = code;

    return static_cast<float>(value);
}

__device__ inline float nvfp4_block_multiplier(const std::uint8_t block_scale_code, const float global_scale)
{
    return __fdiv_rn(e4m3_value(block_scale_code), global_scale);
}

constexpr std::uint32_t e4m3_code_count = 256;

using Nvfp4BlockMultiplierByScaleCode = float[e4m3_code_count];

__device__ inline void derive_nvfp4_block_multiplier_by_scale_code(
    const float global_scale,
    Nvfp4BlockMultiplierByScaleCode& block_multiplier_by_scale_code)
{
    for (std::uint32_t code = threadIdx.x; code < e4m3_code_count; code += blockDim.x) {
        block_multiplier_by_scale_code[code] = nvfp4_block_multiplier(static_cast<std::uint8_t>(code), global_scale);
    }
}

__device__ inline float2 decode_e2m1_pair(const std::uint32_t packed_byte)
{
    const std::uint32_t low_nibble = packed_byte & nvfp4_low_nibble_mask;
    const std::uint32_t high_nibble = (packed_byte >> nvfp4_nibble_bits) & nvfp4_low_nibble_mask;
    const std::uint32_t fp16_pair_bits =
        __byte_perm(
            e2m1_fp16_high_bytes_of_codes_0_to_3,
            e2m1_fp16_high_bytes_of_codes_4_to_7,
            (low_nibble << low_nibble_selector_shift) | (high_nibble << high_nibble_selector_shift))
        | ((low_nibble & nvfp4_sign_bit) << low_nibble_sign_shift)
        | ((high_nibble & nvfp4_sign_bit) << high_nibble_sign_shift);

    return float2 {
        __half2float(__ushort_as_half(static_cast<unsigned short>(fp16_pair_bits & low_fp16_mask))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(fp16_pair_bits >> fp16_bit_count))),
    };
}

__device__ inline void dequantize_e2m1_pair(
    const float2 e2m1_values,
    const float block_multiplier,
    Nvfp4PairWeights& weights)
{
    weights[0] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(e2m1_values.x, block_multiplier)));
    weights[1] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(e2m1_values.y, block_multiplier)));
}

}

#endif
