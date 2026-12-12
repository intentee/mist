#ifndef MIST_BF16_PAIRS_CUH
#define MIST_BF16_PAIRS_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_types.h>

namespace mist {

/// A BF16 is the high 16 bits of an F32 (CUDA 13.2's `cuda_bf16.hpp`: `shl.b32` widens a pair's low element, `and.b32` with `0xffff0000` its high one).
constexpr std::uint32_t bf16_bits = 16;
constexpr std::uint32_t odd_bf16_of_pair_mask = 0xFFFF0000U;

/// Two floats rounded to BF16 in one word, the even element in its low half: one `cvt.rn.bf16x2.f32`.
__device__ inline std::uint32_t packed_bf16_pair(const float even, const float odd)
{
    const __nv_bfloat162_raw pair = __floats2bfloat162_rn(even, odd);
    std::uint32_t bits = 0;

    std::memcpy(&bits, &pair, sizeof(bits));

    return bits;
}

__device__ inline float even_bf16_of_pair(const std::uint32_t pair)
{
    return __uint_as_float(pair << bf16_bits);
}

__device__ inline float odd_bf16_of_pair(const std::uint32_t pair)
{
    return __uint_as_float(pair & odd_bf16_of_pair_mask);
}

__device__ inline bool is_uint4_aligned(const void* const pointer)
{
    std::uintptr_t address = 0U;
    std::memcpy(&address, static_cast<const void*>(&pointer), sizeof(address));
    return (address % sizeof(uint4)) == 0U;
}

}

#endif
