#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "reductions.cuh"

extern "C" __global__ void rms_norm_rows(
    const __nv_bfloat16* const input_rows,
    const float* const scale,
    const double epsilon,
    const std::uint32_t column_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count;
    float sum_of_squares = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const float value = __bfloat162float(input_rows[row_offset + column]);

        sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
    }

    const float row_sum_of_squares = mist::block_sum(sum_of_squares, warp_sums);

    const float inverse_root_mean_square = mist::inverse_root_mean_square(row_sum_of_squares, column_count, epsilon);

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const float value = __bfloat162float(input_rows[row_offset + column]);

        output_rows[row_offset + column] = __float2bfloat16_rn(
            __fmul_rn(__fmul_rn(value, inverse_root_mean_square), scale[column]));
    }
}
