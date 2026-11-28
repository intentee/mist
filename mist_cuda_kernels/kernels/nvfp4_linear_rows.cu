#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "nvfp4.cuh"

extern "C" __global__ void nvfp4_linear_rows(
    const __nv_bfloat16* const input_rows,
    const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const mist::BlockScaleRows<const std::uint8_t> block_scale_rows,
    const mist::GlobalScale<const float> global_scale,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    const mist::Nvfp4WeightRow weight_row {
        packed_weight_rows.elements
            + (static_cast<std::uint64_t>(output_column) * (input_column_count.value / mist::nvfp4_elements_per_packed_byte)),
        block_scale_rows.elements
            + (static_cast<std::uint64_t>(output_column) * (input_column_count.value / mist::nvfp4_elements_per_block)),
        *global_scale.elements,
    };

    for (std::uint32_t row = blockIdx.x; row < row_count.value; row += gridDim.x) {
        const float sum = mist::nvfp4_linear_dot(
            input_rows + (static_cast<std::uint64_t>(row) * input_column_count.value),
            weight_row,
            input_column_count.value);

        if (mist::first_lane_of_warp()) {
            output_rows[(static_cast<std::uint64_t>(row) * output_column_count.value) + output_column] =
                __float2bfloat16_rn(sum);
        }
    }
}
