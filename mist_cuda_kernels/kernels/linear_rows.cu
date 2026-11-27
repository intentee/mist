#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "linear_dot.cuh"

extern "C" __global__ void linear_rows(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const std::uint32_t input_column_count,
    const std::uint32_t output_column_count,
    const std::uint32_t row_count,
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count) {
        return;
    }

    for (std::uint32_t row = blockIdx.x; row < row_count; row += gridDim.x) {
        const float sum = mist::linear_dot(
            input_rows + static_cast<std::uint64_t>(row) * input_column_count,
            weight + static_cast<std::uint64_t>(output_column) * input_column_count,
            input_column_count);

        if (mist::first_lane_of_warp()) {
            output_rows[static_cast<std::uint64_t>(row) * output_column_count + output_column] =
                __float2bfloat16_rn(sum);
        }
    }
}
