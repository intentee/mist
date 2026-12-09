#ifndef MIST_RMS_NORM_VECTORS_CUH
#define MIST_RMS_NORM_VECTORS_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <vector_types.h>

#include "thread_strides.cuh"

namespace mist {

constexpr std::uint32_t rms_norm_max_vectors_per_thread = MIST_RMS_NORM_MAX_VECTORS_PER_THREAD;
constexpr std::uint32_t rms_norm_columns_per_vector = sizeof(uint4) / sizeof(__nv_bfloat16);

using RmsNormBf16Vector = __nv_bfloat16[rms_norm_columns_per_vector];
using RmsNormScaleVector = float[rms_norm_columns_per_vector];

__device__ inline std::uint32_t rms_norm_first_column_at_stride(const std::uint32_t stride)
{
    return thread_item_at_stride(stride) * rms_norm_columns_per_vector;
}

}

#endif
