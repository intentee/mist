#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"

extern "C" __global__ void add_rms_norm_rows(
    const mist::ResidualRows<const __nv_bfloat16> residual_rows,
    const mist::BranchRows<const __nv_bfloat16> branch_rows,
    const float* const scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::SumRows<__nv_bfloat16> sum_rows,
    const mist::NormalizedRows<__nv_bfloat16> normalized_rows)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * column_count;
    float sum_of_squares = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const __nv_bfloat16 sum = __double2bfloat16(__dadd_rn(
            static_cast<double>(__bfloat162float(residual_rows.elements[row_offset + column])),
            static_cast<double>(__bfloat162float(branch_rows.elements[row_offset + column]))));
        const float value = __bfloat162float(sum);

        sum_rows.elements[row_offset + column] = sum;
        sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
    }

    const float row_sum_of_squares = mist::block_sum(sum_of_squares, warp_sums);
    const float inverse_root_mean_square = __fdiv_rn(
        1.0F,
        __fsqrt_rn(__fadd_rn(
            __fdiv_rn(row_sum_of_squares, static_cast<float>(column_count)),
            __double2float_rn(epsilon))));

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        const float value = __bfloat162float(sum_rows.elements[row_offset + column]);

        normalized_rows.elements[row_offset + column] = __float2bfloat16_rn(
            __fmul_rn(__fmul_rn(value, inverse_root_mean_square), scale[column]));
    }
}
