#ifndef MIST_KV_CACHE_ELEMENT_CUH
#define MIST_KV_CACHE_ELEMENT_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "widening.cuh"

namespace mist {

struct UnscaledBf16KvCache {
    using Element = __nv_bfloat16;
};

struct StaticallyScaledFp8E4m3KvCache {
    using Element = __nv_fp8_e4m3;

    float key_scale;
    float value_scale;
};

__device__ inline __nv_bfloat16 encoded_key(const UnscaledBf16KvCache /*cache*/, const __nv_bfloat16 key)
{
    return key;
}

__device__ inline __nv_bfloat16 encoded_value(const UnscaledBf16KvCache /*cache*/, const __nv_bfloat16 value)
{
    return value;
}

__device__ inline __nv_fp8_e4m3 encoded_key(const StaticallyScaledFp8E4m3KvCache cache, const __nv_bfloat16 key)
{
    return __nv_fp8_e4m3(__fdiv_rn(widened(key), cache.key_scale));
}

__device__ inline __nv_fp8_e4m3 encoded_value(const StaticallyScaledFp8E4m3KvCache cache, const __nv_bfloat16 value)
{
    return __nv_fp8_e4m3(__fdiv_rn(widened(value), cache.value_scale));
}

__device__ inline float attention_score_scale(const UnscaledBf16KvCache /*cache*/, const double attention_scale)
{
    return __double2float_rn(attention_scale);
}

__device__ inline float attention_score_scale(const StaticallyScaledFp8E4m3KvCache cache, const double attention_scale)
{
    return __double2float_rn(__dmul_rn(attention_scale, static_cast<double>(cache.key_scale)));
}

__device__ inline float scaled_by_value_scale(const UnscaledBf16KvCache /*cache*/, const float value)
{
    return value;
}

__device__ inline float scaled_by_value_scale(const StaticallyScaledFp8E4m3KvCache cache, const float value)
{
    return __fmul_rn(value, cache.value_scale);
}

}

#endif
