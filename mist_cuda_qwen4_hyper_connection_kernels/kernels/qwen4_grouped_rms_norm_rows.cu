#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

constexpr float unit_weight_offset = 1.0F;
constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);
constexpr std::uint32_t rms_norm_block_threads = 256U;
constexpr std::uint32_t single_pass_group_size = rms_norm_block_threads * bf16_per_uint4;

__device__ inline void unpack_uint4_bf16(const __nv_bfloat16* const source, float (&values)[bf16_per_uint4])
{
    uint4 raw {};
    std::memcpy(&raw, __builtin_assume_aligned(source, sizeof(uint4)), sizeof(raw));
    const std::uint32_t words[words_per_uint4] {raw.x, raw.y, raw.z, raw.w};

#pragma unroll
    for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
        values[idx * 2U] = mist::even_bf16_of_pair(words[idx]);
        values[(idx * 2U) + 1U] = mist::odd_bf16_of_pair(words[idx]);
    }
}

__device__ inline void pack_uint4_bf16(const float (&values)[bf16_per_uint4], __nv_bfloat16* const destination)
{
    const uint4 packed {
        mist::packed_bf16_pair(values[0], values[1]),
        mist::packed_bf16_pair(values[2], values[3]),
        mist::packed_bf16_pair(values[4], values[5]),
        mist::packed_bf16_pair(values[6], values[7]),
    };
    std::memcpy(__builtin_assume_aligned(destination, sizeof(uint4)), &packed, sizeof(packed));
}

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

    __shared__ mist::BlockReductionScratch<double> warp_sums;

    const std::uint64_t total_groups = static_cast<std::uint64_t>(token_count.value) * group_count.value;
    const std::uint64_t linear_group = blockIdx.x;

    if (linear_group >= total_groups) {
        return;
    }

    const std::uint64_t group_in_token = linear_group % group_count.value;
    const std::uint64_t input_group_offset = linear_group * group_size.value;
    const std::uint64_t weight_group_offset = group_in_token * group_size.value;

    if (group_size.value == single_pass_group_size && blockDim.x == rms_norm_block_threads &&
        mist::is_uint4_aligned(input_rows) && mist::is_uint4_aligned(weight.elements) &&
        mist::is_uint4_aligned(output_rows)) {
        const std::uint64_t col_offset = static_cast<std::uint64_t>(threadIdx.x) * bf16_per_uint4;
        float cached_values[bf16_per_uint4];
        unpack_uint4_bf16(&input_rows[input_group_offset + col_offset], cached_values);

        double sum_of_squares = 0.0;
#pragma unroll
        for (const float value : cached_values) {
            const auto widened_value = static_cast<double>(value);
            sum_of_squares = __fma_rn(widened_value, widened_value, sum_of_squares);
        }

        const double total_sum_of_squares = mist::block_sum(sum_of_squares, warp_sums);
        const float inverse_rms = mist::inverse_root_mean_square(
            __double2float_rn(total_sum_of_squares), group_size.value, epsilon.value);

        float weight_values[bf16_per_uint4];
        unpack_uint4_bf16(&weight.elements[weight_group_offset + col_offset], weight_values);

        float output_values[bf16_per_uint4];
#pragma unroll
        for (std::size_t idx = 0U; idx < bf16_per_uint4; ++idx) {
            const float weight_scale = __fadd_rn(unit_weight_offset, weight_values[idx]);
            output_values[idx] = __fmul_rn(__fmul_rn(cached_values[idx], inverse_rms), weight_scale);
        }
        pack_uint4_bf16(output_values, &output_rows[input_group_offset + col_offset]);
        return;
    }

    double sum_of_squares = 0.0;

    for (std::uint32_t column = threadIdx.x; column < group_size.value; column += blockDim.x) {
        const auto value = static_cast<double>(mist::widened(input_rows[input_group_offset + column]));

        sum_of_squares = __fma_rn(value, value, sum_of_squares);
    }

    const double total_sum_of_squares = mist::block_sum(sum_of_squares, warp_sums);
    const float inverse_rms = mist::inverse_root_mean_square(
        __double2float_rn(total_sum_of_squares), group_size.value, epsilon.value);

    for (std::uint32_t column = threadIdx.x; column < group_size.value; column += blockDim.x) {
        const float value = mist::widened(input_rows[input_group_offset + column]);
        const float weight_scale = __fadd_rn(unit_weight_offset, mist::widened(weight.elements[weight_group_offset + column]));

        output_rows[input_group_offset + column] =
            __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inverse_rms), weight_scale));
    }
}
