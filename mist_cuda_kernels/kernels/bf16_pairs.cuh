#ifndef MIST_BF16_PAIRS_CUH
#define MIST_BF16_PAIRS_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>

namespace mist {

/// A BF16 is the high 16 bits of an F32 (CUDA 13.2's `cuda_bf16.hpp`: `shl.b32` widens a pair's low element, `and.b32` with `0xffff0000` its high one).
constexpr std::uint32_t bf16_bits = 16;
constexpr std::uint32_t high_bf16_of_pair_mask = 0xFFFF0000U;

/// Two floats rounded to BF16 in one word, the first in its low half: one `cvt.rn.bf16x2.f32`.
__device__ inline std::uint32_t packed_bf16_pair(const float low, const float high)
{
    const __nv_bfloat162_raw pair = __floats2bfloat162_rn(low, high);
    std::uint32_t bits = 0;

    std::memcpy(&bits, &pair, sizeof(bits));

    return bits;
}

__device__ inline float low_bf16_of_pair(const std::uint32_t pair)
{
    return __uint_as_float(pair << bf16_bits);
}

__device__ inline float high_bf16_of_pair(const std::uint32_t pair)
{
    return __uint_as_float(pair & high_bf16_of_pair_mask);
}

}

#endif
