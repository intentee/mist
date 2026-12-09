#ifndef MIST_ACTIVATIONS_CUH
#define MIST_ACTIVATIONS_CUH

#include <cmath>

#include <cuda_bf16.h>

#include "widening.cuh"

namespace mist {

__device__ inline float sigmoid(const float value)
{
    const float exponential = expf(-fabsf(value));
    const float denominator = __fadd_rn(1.0F, exponential);

    return __fdiv_rn(value >= 0.0F ? 1.0F : exponential, denominator);
}

struct SwigluInputs {
    __nv_bfloat16 gate;
    __nv_bfloat16 up;
};

__device__ inline __nv_bfloat16 swiglu(const SwigluInputs inputs)
{
    const float gate_value = widened(inputs.gate);

    return __float2bfloat16_rn(__fmul_rn(__fmul_rn(gate_value, sigmoid(gate_value)), widened(inputs.up)));
}

}

#endif
