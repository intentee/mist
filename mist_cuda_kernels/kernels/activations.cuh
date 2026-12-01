#ifndef MIST_ACTIVATIONS_CUH
#define MIST_ACTIVATIONS_CUH

#include <cmath>

namespace mist {

__device__ inline float sigmoid(const float value)
{
    const float exponential = expf(-fabsf(value));
    const float denominator = __fadd_rn(1.0F, exponential);

    return __fdiv_rn(value >= 0.0F ? 1.0F : exponential, denominator);
}

}

#endif
