#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "linear_dot.cuh"

extern "C" __global__ void f32_affine_rows(
    const float* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const bias,
    const std::uint32_t input_column_count,
    const std::uint32_t output_column_count,
    const std::uint32_t row_count,
    float* const output_rows)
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
                __fadd_rn(sum, bias[output_column]);
        }
    }
}
