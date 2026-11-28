#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"

extern "C" __global__ void fp8_e4m3_linear_rows(
    const __nv_fp8_e4m3* const input_code_rows,
    const mist::TokenScales<const float> token_scales,
    const mist::WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const mist::OutputChannelScales<const float> output_channel_scales,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    const float output_channel_scale = output_channel_scales.elements[output_column];

    mist::project_rows(
        input_code_rows,
        mist::ElementWeightRow<__nv_fp8_e4m3> {
            weight_code_rows.elements + (static_cast<std::uint64_t>(output_column) * input_column_count.value)},
        input_column_count,
        row_count,
        [&](const std::uint32_t row, const float sum) {
            output_rows[(static_cast<std::uint64_t>(row) * output_column_count.value) + output_column] =
                __float2bfloat16_rn(__fmul_rn(token_scales.elements[row], __fmul_rn(output_channel_scale, sum)));
        });
}
