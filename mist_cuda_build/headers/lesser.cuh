#ifndef MIST_LESSER_CUH
#define MIST_LESSER_CUH

#include <cstdint>

namespace mist {

__device__ inline std::uint32_t lesser(const std::uint32_t left, const std::uint32_t right)
{
    return left < right ? left : right;
}

}

#endif
