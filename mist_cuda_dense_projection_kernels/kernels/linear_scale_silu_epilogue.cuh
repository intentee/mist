#ifndef MIST_LINEAR_SCALE_SILU_EPILOGUE_CUH
#define MIST_LINEAR_SCALE_SILU_EPILOGUE_CUH

#include <cuda_bf16.h>

#include "activations.cuh"
#include "linear_dot_row_tiles.cuh"
#include "widening.cuh"

namespace mist {

struct ScaleSiluFactor {
    float value;
};

__device__ inline float apply_bf16_scale_silu(const float sum, const float pre_silu_scale)
{
    const float scaled = __fmul_rn(widened(__float2bfloat16_rn(sum)), pre_silu_scale);

    return __fmul_rn(scaled, sigmoid(scaled));
}

}

#endif
