#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "reductions.cuh"

extern "C" __global__ void low_rank_updated_linear_rows(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const low_rank_rows,
    const float* const up_weight,
    const mist::LowRankUpdateScale scale,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::LowRankUpdateRank rank,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    for (std::uint32_t first_row = blockIdx.x * mist::projection_rows_kernel_rows_per_group; first_row < row_count.value;
         first_row += gridDim.x * mist::projection_rows_kernel_rows_per_group) {
        mist::RowGroupLaneSums base_lane_sums {};
        mist::RowGroupLaneSums update_lane_sums {};

        mist::accumulate_row_group_lane_sums(
            mist::projection_row_group(input_rows, first_row, row_count, input_column_count),
            mist::ElementWeightRow<__nv_bfloat16> {
                weight + (static_cast<std::uint64_t>(output_column) * input_column_count.value)},
            base_lane_sums);
        mist::accumulate_row_group_lane_sums(
            mist::projection_row_group(low_rank_rows, first_row, row_count, mist::InputColumnCount {rank.value}),
            mist::ElementWeightRow<float> {up_weight + (static_cast<std::uint64_t>(output_column) * rank.value)},
            update_lane_sums);

#pragma unroll
        for (std::uint32_t group_row = 0; group_row < mist::projection_rows_kernel_rows_per_group; ++group_row) {
            const float base = mist::warp_sum(base_lane_sums[group_row]);
            const float update = mist::warp_sum(update_lane_sums[group_row]);

            if (first_row + group_row < row_count.value && mist::first_lane_of_warp()) {
                output_rows[(static_cast<std::uint64_t>(first_row + group_row) * output_column_count.value) + output_column] =
                    __float2bfloat16_rn(__fmaf_rn(__double2float_rn(scale.value), update, base));
            }
        }
    }
}
