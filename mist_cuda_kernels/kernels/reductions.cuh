#ifndef MIST_REDUCTIONS_CUH
#define MIST_REDUCTIONS_CUH

namespace mist {

constexpr unsigned int full_warp_mask = 0xffffffffU;
constexpr unsigned int threads_per_warp = 32;
constexpr int first_butterfly_lane_mask = static_cast<int>(threads_per_warp / 2);

template <typename Value>
using BlockSumScratch = Value[threads_per_warp + 1];

__device__ inline float rounded_sum(const float left, const float right)
{
    return __fadd_rn(left, right);
}

__device__ inline double rounded_sum(const double left, const double right)
{
    return __dadd_rn(left, right);
}

template <typename Value>
__device__ Value warp_sum(Value value)
{
    for (int lane_offset = first_butterfly_lane_mask; lane_offset > 0; lane_offset /= 2) {
        value = rounded_sum(value, __shfl_xor_sync(full_warp_mask, value, lane_offset));
    }

    return value;
}

template <typename Value>
__device__ Value block_sum(const Value value, BlockSumScratch<Value>& warp_sums)
{
    const unsigned int lane = threadIdx.x % threads_per_warp;
    const unsigned int warp = threadIdx.x / threads_per_warp;
    const Value warp_value = warp_sum(value);

    __syncthreads();

    if (lane == 0) {
        warp_sums[warp] = warp_value;
    }

    __syncthreads();

    if (warp == 0) {
        const Value block_value =
            warp_sum(lane < blockDim.x / threads_per_warp ? warp_sums[lane] : Value{0});

        if (lane == 0) {
            warp_sums[threads_per_warp] = block_value;
        }
    }

    __syncthreads();

    return warp_sums[threads_per_warp];
}

}

#endif
