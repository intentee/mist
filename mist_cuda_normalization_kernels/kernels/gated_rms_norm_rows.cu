#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t max_column_groups = MIST_MAX_THREADS_PER_BLOCK / mist::threads_per_warp;
constexpr std::uint32_t max_cached_groups = 8U;
constexpr std::uint32_t max_cached_columns = max_cached_groups * mist::threads_per_warp;

struct GatedRmsNormRowArgs {
    const __nv_bfloat16* input_rows;
    const __nv_bfloat16* gate_rows;
    const float* scale;
    double epsilon;
    std::uint32_t column_count;
    std::uint32_t column_groups;
    std::uint32_t column_group_threads;
    std::uint32_t lane;
    std::uint64_t row_offset;
    __nv_bfloat16* output_rows;
};

__device__ inline void gated_rms_norm_row_cached(const GatedRmsNormRowArgs& args)
{
    float cached_values[max_cached_groups];
    float lane_group_sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t group = 0U; group < max_cached_groups; ++group) {
        cached_values[group] = 0.0F;

        if (group < args.column_groups) {
            const std::uint32_t column = (group * mist::threads_per_warp) + args.lane;
            float group_sum = 0.0F;

            if (column < args.column_count) {
                const float value = __bfloat162float(args.input_rows[args.row_offset + column]);

                cached_values[group] = value;
                group_sum = __fmaf_rn(value, value, group_sum);
            }

            group_sum = mist::warp_sum(group_sum);

            if (group == args.lane) {
                lane_group_sum_of_squares = group_sum;
            }
        }
    }

    const float inverse_root_mean_square =
        mist::inverse_root_mean_square(mist::warp_sum(lane_group_sum_of_squares), args.column_count, args.epsilon);

#pragma unroll
    for (std::uint32_t group = 0U; group < max_cached_groups; ++group) {
        const std::uint32_t column = (group * mist::threads_per_warp) + args.lane;

        if (group < args.column_groups && column < args.column_count) {
            const float gate = __bfloat162float(args.gate_rows[args.row_offset + column]);

            args.output_rows[args.row_offset + column] = __float2bfloat16_rn(__fmul_rn(
                __fmul_rn(__fmul_rn(cached_values[group], inverse_root_mean_square), args.scale[column]),
                mist::sigmoid(gate)));
        }
    }
}

__device__ inline void gated_rms_norm_row_general(const GatedRmsNormRowArgs& args)
{
    float lane_group_sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t group = 0U; group < max_column_groups; ++group) {
        if (group < args.column_groups) {
            float group_sum = 0.0F;

            for (std::uint32_t column = (group * mist::threads_per_warp) + args.lane;
                 column < args.column_count;
                 column += args.column_group_threads) {
                const float value = __bfloat162float(args.input_rows[args.row_offset + column]);

                group_sum = __fmaf_rn(value, value, group_sum);
            }

            group_sum = mist::warp_sum(group_sum);

            if (group == args.lane) {
                lane_group_sum_of_squares = group_sum;
            }
        }
    }

    const float inverse_root_mean_square =
        mist::inverse_root_mean_square(mist::warp_sum(lane_group_sum_of_squares), args.column_count, args.epsilon);

    for (std::uint32_t column = args.lane; column < args.column_count; column += mist::threads_per_warp) {
        const float value = __bfloat162float(args.input_rows[args.row_offset + column]);
        const float gate = __bfloat162float(args.gate_rows[args.row_offset + column]);

        args.output_rows[args.row_offset + column] = __float2bfloat16_rn(__fmul_rn(
            __fmul_rn(__fmul_rn(value, inverse_root_mean_square), args.scale[column]),
            mist::sigmoid(gate)));
    }
}

}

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

    const std::uint32_t row = (blockIdx.x * (blockDim.x / mist::threads_per_warp)) + (threadIdx.x / mist::threads_per_warp);

    if (row >= row_count.value) {
        return;
    }

    const std::uint32_t whole_warp_columns =
        ((column_count + mist::threads_per_warp - 1U) / mist::threads_per_warp) * mist::threads_per_warp;
    const std::uint32_t column_group_threads =
        whole_warp_columns < MIST_MAX_THREADS_PER_BLOCK ? whole_warp_columns : MIST_MAX_THREADS_PER_BLOCK;
    const GatedRmsNormRowArgs args {
        input_rows,
        gate_rows.elements,
        scale,
        epsilon,
        column_count,
        column_group_threads / mist::threads_per_warp,
        column_group_threads,
        threadIdx.x % mist::threads_per_warp,
        static_cast<std::uint64_t>(row) * column_count,
        output_rows,
    };

    if (column_count <= max_cached_columns) {
        gated_rms_norm_row_cached(args);
    } else {
        gated_rms_norm_row_general(args);
    }
}
