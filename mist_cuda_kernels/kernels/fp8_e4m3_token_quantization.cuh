#ifndef MIST_FP8_E4M3_TOKEN_QUANTIZATION_CUH
#define MIST_FP8_E4M3_TOKEN_QUANTIZATION_CUH

#include <cmath>

#include <cuda_fp8.h>

namespace mist {

__device__ inline float fp8_e4m3_token_scale(const float row_absolute_maximum)
{
    return fmaxf(
        __fdiv_rn(row_absolute_maximum, __uint_as_float(static_cast<unsigned int>(MIST_FP8_E4M3_MAX_FINITE_MAGNITUDE_F32_BITS))),
        __uint_as_float(static_cast<unsigned int>(MIST_FP8_E4M3_MINIMUM_ALLOWED_TOKEN_SCALE_F32_BITS)));
}

__device__ inline __nv_fp8_e4m3 fp8_e4m3_token_code(const float value, const float token_scale)
{
    return __nv_fp8_e4m3(__fdiv_rn(value, token_scale));
}

}

#endif
