#ifndef MIST_THREAD_STRIDES_CUH
#define MIST_THREAD_STRIDES_CUH

#include <cstdint>
#include <type_traits>

namespace mist {

template <std::uint32_t MaxStridesPerThread, typename Body>
__device__ inline void dispatch_on_strides_per_thread(const std::uint32_t item_count, const Body body)
{
    if constexpr (MaxStridesPerThread > 1) {
        if (item_count <= (MaxStridesPerThread - 1) * blockDim.x) {
            dispatch_on_strides_per_thread<MaxStridesPerThread - 1>(item_count, body);

            return;
        }
    }

    body(std::integral_constant<std::uint32_t, MaxStridesPerThread> {});
}

__device__ inline std::uint32_t thread_item_at_stride(const std::uint32_t stride_index)
{
    return threadIdx.x + (stride_index * blockDim.x);
}

}

#endif
