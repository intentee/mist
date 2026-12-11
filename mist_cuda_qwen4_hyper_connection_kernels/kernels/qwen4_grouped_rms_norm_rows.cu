#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr float unit_weight_offset = 1.0F;

}

extern "C" __global__ void qwen4_grouped_rms_norm_rows(
    const __nv_bfloat16* const input_rows,
    const mist::WeightRows<const __nv_bfloat16> weight,
    const mist::Epsilon epsilon,
    const mist::HyperGroupCount group_count,
    const mist::HyperGroupSize group_size,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const std::uint64_t total_groups = static_cast<std::uint64_t>(token_count.value) * group_count.value;
    const std::uint64_t linear_group = blockIdx.x;

    if (linear_group >= total_groups) {
        return;
    }

    const std::uint64_t group_in_token = linear_group % group_count.value;
    const std::uint64_t input_group_offset = linear_group * group_size.value;
    const std::uint64_t weight_group_offset = group_in_token * group_size.value;
    float sum_of_squares = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < group_size.value; column += blockDim.x) {
        const float value = mist::widened(input_rows[input_group_offset + column]);

        sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
    }

    const float inverse_rms = mist::inverse_root_mean_square(
        mist::block_sum(sum_of_squares, warp_sums), group_size.value, epsilon.value);

    for (std::uint32_t column = threadIdx.x; column < group_size.value; column += blockDim.x) {
        const float value = mist::widened(input_rows[input_group_offset + column]);
        const float weight_scale = __fadd_rn(unit_weight_offset, mist::widened(weight.elements[weight_group_offset + column]));

        output_rows[input_group_offset + column] =
            __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inverse_rms), weight_scale));
    }
}
