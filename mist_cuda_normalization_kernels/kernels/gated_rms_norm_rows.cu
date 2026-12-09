#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "activations.cuh"
#include "reductions.cuh"

extern "C" __global__ void gated_rms_norm_rows(
    const __nv_bfloat16* const input_rows,
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const float* const scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    constexpr std::uint32_t max_column_groups = MIST_MAX_THREADS_PER_BLOCK / mist::threads_per_warp;
    const std::uint32_t row = (blockIdx.x * (blockDim.x / mist::threads_per_warp)) + (threadIdx.x / mist::threads_per_warp);

    if (row >= row_count.value) {
        return;
    }

    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t whole_warp_columns = ((column_count + mist::threads_per_warp - 1) / mist::threads_per_warp) * mist::threads_per_warp;
    const std::uint32_t column_group_threads = whole_warp_columns < MIST_MAX_THREADS_PER_BLOCK ? whole_warp_columns : MIST_MAX_THREADS_PER_BLOCK;
    const std::uint32_t column_groups = column_group_threads / mist::threads_per_warp;
    const std::uint64_t row_offset = static_cast<std::uint64_t>(row) * column_count;
    float group_sums_of_squares[max_column_groups];
    float lane_group_sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t group = 0; group < max_column_groups; ++group) {
        group_sums_of_squares[group] = 0.0F;

        if (group < column_groups) {
            for (std::uint32_t column = (group * mist::threads_per_warp) + lane; column < column_count; column += column_group_threads) {
                const float value = __bfloat162float(input_rows[row_offset + column]);

                group_sums_of_squares[group] = __fmaf_rn(value, value, group_sums_of_squares[group]);
            }

            group_sums_of_squares[group] = mist::warp_sum(group_sums_of_squares[group]);

            if (group == lane) {
                lane_group_sum_of_squares = group_sums_of_squares[group];
            }
        }
    }

    const float inverse_root_mean_square =
        mist::inverse_root_mean_square(mist::warp_sum(lane_group_sum_of_squares), column_count, epsilon);

    for (std::uint32_t column = lane; column < column_count; column += mist::threads_per_warp) {
        const float value = __bfloat162float(input_rows[row_offset + column]);
        const float gate = __bfloat162float(gate_rows.elements[row_offset + column]);

        output_rows[row_offset + column] = __float2bfloat16_rn(__fmul_rn(
            __fmul_rn(__fmul_rn(value, inverse_root_mean_square), scale[column]),
            __fmul_rn(gate, mist::sigmoid(gate))));
    }
}
