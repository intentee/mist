#ifndef MIST_REDUCTIONS_CUH
#define MIST_REDUCTIONS_CUH

#include <cuda/std/limits>

namespace mist {

/// One bit for each lane of a whole warp: the member mask CUDA 13.2's CCCL gives a 32-thread warp (`cub/util_ptx.cuh`, `WarpMask`).
constexpr unsigned int full_warp_mask = 0xffffffffU;
/// Threads per warp: `warp_size` = 32 in CUDA 13.2's CCCL `cuda/__device/arch_traits.h`.
constexpr unsigned int threads_per_warp = 32;
constexpr int first_butterfly_lane_mask = static_cast<int>(threads_per_warp / 2);

template <typename Value>
using BlockReductionScratch = Value[threads_per_warp + 1];

__device__ inline float rounded_sum(const float left, const float right)
{
    return __fadd_rn(left, right);
}

__device__ inline double rounded_sum(const double left, const double right)
{
    return __dadd_rn(left, right);
}

struct Sum {
    template <typename Value>
    __device__ Value operator()(const Value left, const Value right) const
    {
        return rounded_sum(left, right);
    }

    template <typename Value>
    __device__ static constexpr Value identity()
    {
        return Value{0};
    }
};

struct Maximum {
    __device__ float operator()(const float left, const float right) const
    {
        return fmaxf(left, right);
    }

    template <typename Value>
    __device__ static constexpr Value identity()
    {
        return -cuda::std::numeric_limits<Value>::infinity();
    }
};

template <typename Value, typename Combination>
__device__ Value warp_reduction(Value value, const Combination combination)
{
    for (int lane_offset = first_butterfly_lane_mask; lane_offset > 0; lane_offset /= 2) {
        value = combination(value, __shfl_xor_sync(full_warp_mask, value, lane_offset));
    }

    return value;
}

template <typename Value, typename Combination>
__device__ Value block_reduction(
    const Value value,
    BlockReductionScratch<Value>& warp_values,
    const Combination combination)
{
    const unsigned int lane = threadIdx.x % threads_per_warp;
    const unsigned int warp = threadIdx.x / threads_per_warp;
    const Value warp_value = warp_reduction(value, combination);

    __syncthreads();

    if (lane == 0) {
        warp_values[warp] = warp_value;
    }

    __syncthreads();

    if (warp == 0) {
        const Value block_value = warp_reduction(
            lane < blockDim.x / threads_per_warp ? warp_values[lane]
                                                 : Combination::template identity<Value>(),
            combination);

        if (lane == 0) {
            warp_values[threads_per_warp] = block_value;
        }
    }

    __syncthreads();

    return warp_values[threads_per_warp];
}

template <typename Value>
__device__ Value warp_sum(const Value value)
{
    return warp_reduction(value, Sum {});
}

template <typename Value>
__device__ Value block_sum(const Value value, BlockReductionScratch<Value>& warp_sums)
{
    return block_reduction(value, warp_sums, Sum {});
}

__device__ inline float block_maximum(const float value, BlockReductionScratch<float>& warp_maxima)
{
    return block_reduction(value, warp_maxima, Maximum {});
}

}

#endif
