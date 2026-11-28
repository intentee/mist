#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_dot.cuh"
#include "projection_output_segments.cuh"

extern "C" __global__ void split_output_linear_rows(
    const __nv_bfloat16* const input_rows,
    const __nv_bfloat16* const weight,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const mist::ProjectionOutputSegments output_segments)
{
    cudaGridDependencySynchronize();

    const std::uint32_t output_column = mist::warp_output_column();

    if (output_column >= output_column_count.value) {
        return;
    }

    const mist::ProjectionOutputPlacement placement =
        mist::projection_output_placement(output_segments, output_column);

    mist::project_rows(
        input_rows,
        mist::ElementWeightRow<__nv_bfloat16> {weight + (static_cast<std::uint64_t>(output_column) * input_column_count.value)},
        input_column_count,
        row_count,
        [&](const std::uint32_t row, const float sum) {
            placement.output_rows[(static_cast<std::uint64_t>(row) * placement.segment_column_count) + placement.segment_column] =
                __float2bfloat16_rn(sum);
        });
}
