#ifndef MIST_NVFP4_CUH
#define MIST_NVFP4_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace mist {

constexpr std::uint32_t nvfp4_elements_per_packed_byte = 2;
constexpr std::uint32_t nvfp4_elements_per_block = 16;
constexpr std::uint32_t nvfp4_magnitude_mask = 0x7U;
constexpr std::uint32_t nvfp4_sign_bit = 0x8U;
constexpr std::uint32_t nvfp4_nibble_bits = 4;
constexpr std::uint32_t nvfp4_low_nibble_mask = 0xFU;
constexpr std::uint32_t float_exponent_shift = 23;
constexpr std::uint32_t float_leading_mantissa_shift = 22;
constexpr std::uint32_t float_sign_shift_from_nibble_sign = 28;
constexpr std::uint32_t e2m1_exponent_bias_offset = 126;

__device__ inline float e2m1_value(const std::uint32_t nibble)
{
    const std::uint32_t magnitude_bits = nibble & nvfp4_magnitude_mask;
    const std::uint32_t exponent_bits = magnitude_bits >> 1U;
    const std::uint32_t mantissa_bit = magnitude_bits & 1U;
    const std::uint32_t magnitude_float_bits = exponent_bits == 0U
        ? mantissa_bit * (e2m1_exponent_bias_offset << float_exponent_shift)
        : ((exponent_bits + e2m1_exponent_bias_offset) << float_exponent_shift)
            | (mantissa_bit << float_leading_mantissa_shift);

    return __uint_as_float(
        magnitude_float_bits | ((nibble & nvfp4_sign_bit) << float_sign_shift_from_nibble_sign));
}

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

__device__ inline float nvfp4_weight(const std::uint32_t nibble, const float block_multiplier)
{
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(e2m1_value(nibble), block_multiplier)));
}

__device__ inline std::uint32_t nvfp4_nibble(const std::uint8_t packed_byte, const std::uint32_t element_in_byte)
{
    return (static_cast<std::uint32_t>(packed_byte) >> (element_in_byte * nvfp4_nibble_bits)) & nvfp4_low_nibble_mask;
}

}

#endif
