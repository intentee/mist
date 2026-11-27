#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"

extern "C" __global__ void f32_affine_rows(
    const float* const input_rows,
    const __nv_bfloat16* const weight,
    const float* const bias,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    float* const output_rows)
{
    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    for (std::uint32_t row = blockIdx.x; row < row_count.value; row += gridDim.x) {
        const float sum = mist::linear_dot(
            input_rows + (static_cast<std::uint64_t>(row) * input_column_count.value),
            weight + (static_cast<std::uint64_t>(output_column) * input_column_count.value),
            input_column_count.value);

        if (mist::first_lane_of_warp()) {
            output_rows[(static_cast<std::uint64_t>(row) * output_column_count.value) + output_column] =
                __fadd_rn(sum, bias[output_column]);
        }
    }
}
