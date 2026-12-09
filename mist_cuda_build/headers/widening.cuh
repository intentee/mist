#ifndef MIST_WIDENING_CUH
#define MIST_WIDENING_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace mist {

__device__ inline float widened(const __nv_bfloat16 value)
{
    return __bfloat162float(value);
}

__device__ inline float widened(const float value)
{
    return value;
}

__device__ inline float widened(const __nv_fp8_e4m3 value)
{
    return static_cast<float>(value);
}

}

#endif
