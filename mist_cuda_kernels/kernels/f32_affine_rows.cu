#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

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
    cudaGridDependencySynchronize();

    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    mist::project_rows(
        input_rows,
        mist::ElementWeightRow<__nv_bfloat16> {weight + (static_cast<std::uint64_t>(output_column) * input_column_count.value)},
        input_column_count,
        row_count,
        [&](const std::uint32_t row, const float sum) {
            output_rows[(static_cast<std::uint64_t>(row) * output_column_count.value) + output_column] =
                __fadd_rn(sum, bias[output_column]);
        });
}
