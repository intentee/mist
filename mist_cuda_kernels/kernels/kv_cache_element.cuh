#ifndef MIST_KV_CACHE_ELEMENT_CUH
#define MIST_KV_CACHE_ELEMENT_CUH

#include <type_traits>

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

template <typename KvCache>
inline constexpr bool is_statically_scaled_kv_cache = std::is_same_v<KvCache, StaticallyScaledFp8E4m3KvCache>;

template <typename KvCache>
__device__ inline typename KvCache::Element encoded_key(const KvCache cache, const __nv_bfloat16 key)
{
    if constexpr (is_statically_scaled_kv_cache<KvCache>) {
        return __nv_fp8_e4m3(__fdiv_rn(widened(key), cache.key_scale));
    } else {
        return key;
    }
}

template <typename KvCache>
__device__ inline typename KvCache::Element encoded_value(const KvCache cache, const __nv_bfloat16 value)
{
    if constexpr (is_statically_scaled_kv_cache<KvCache>) {
        return __nv_fp8_e4m3(__fdiv_rn(widened(value), cache.value_scale));
    } else {
        return value;
    }
}

template <typename KvCache>
__device__ inline float attention_score_scale(const KvCache cache, const double attention_scale)
{
    if constexpr (is_statically_scaled_kv_cache<KvCache>) {
        return __double2float_rn(__dmul_rn(attention_scale, static_cast<double>(cache.key_scale)));
    } else {
        return __double2float_rn(attention_scale);
    }
}

template <typename KvCache>
__device__ inline float scaled_by_value_scale(const KvCache cache, const float value)
{
    if constexpr (is_statically_scaled_kv_cache<KvCache>) {
        return __fmul_rn(value, cache.value_scale);
    } else {
        return value;
    }
}

}

#endif
