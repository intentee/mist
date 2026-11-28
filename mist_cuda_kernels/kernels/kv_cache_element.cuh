#ifndef MIST_KV_CACHE_ELEMENT_CUH
#define MIST_KV_CACHE_ELEMENT_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace mist {

struct UnscaledBf16KvCache {
    using Element = __nv_bfloat16;
};

struct StaticallyScaledFp8E4m3KvCache {
    using Element = __nv_fp8_storage_t;

    float key_scale;
    float value_scale;
};

__device__ inline __nv_bfloat16 stored_key(const UnscaledBf16KvCache /*cache*/, const __nv_bfloat16 key)
{
    return key;
}

__device__ inline __nv_bfloat16 stored_value(const UnscaledBf16KvCache /*cache*/, const __nv_bfloat16 value)
{
    return value;
}

__device__ inline __nv_fp8_storage_t fp8_e4m3_code_of(const float value)
{
    return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

__device__ inline __nv_fp8_storage_t stored_key(const StaticallyScaledFp8E4m3KvCache cache, const __nv_bfloat16 key)
{
    return fp8_e4m3_code_of(__fdiv_rn(__bfloat162float(key), cache.key_scale));
}

__device__ inline __nv_fp8_storage_t stored_value(const StaticallyScaledFp8E4m3KvCache cache, const __nv_bfloat16 value)
{
    return fp8_e4m3_code_of(__fdiv_rn(__bfloat162float(value), cache.value_scale));
}

__device__ inline float cached_element(const __nv_bfloat16 element)
{
    return __bfloat162float(element);
}

__device__ inline float cached_element(const __nv_fp8_storage_t code)
{
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
}

__device__ inline float key_score_scale(const UnscaledBf16KvCache /*cache*/, const double attention_scale)
{
    return __double2float_rn(attention_scale);
}

__device__ inline float key_score_scale(const StaticallyScaledFp8E4m3KvCache cache, const double attention_scale)
{
    return __double2float_rn(__dmul_rn(attention_scale, static_cast<double>(cache.key_scale)));
}

__device__ inline float attended_value(const UnscaledBf16KvCache /*cache*/, const float value)
{
    return value;
}

__device__ inline float attended_value(const StaticallyScaledFp8E4m3KvCache cache, const float value)
{
    return __fmul_rn(value, cache.value_scale);
}

}

#endif
