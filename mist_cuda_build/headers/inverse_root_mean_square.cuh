#ifndef MIST_INVERSE_ROOT_MEAN_SQUARE_CUH
#define MIST_INVERSE_ROOT_MEAN_SQUARE_CUH

#include <cstdint>

#include <cuda_runtime_api.h>

namespace mist {

__device__ inline float inverse_root_mean_square(const float sum_of_squares, const std::uint32_t column_count, const double epsilon)
{
    return __fdiv_rn(
        1.0F, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_of_squares, static_cast<float>(column_count)), __double2float_rn(epsilon))));
}

}

#endif
