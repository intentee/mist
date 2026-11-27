#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include "layer_norm_row.cuh"

extern "C" __global__ void f32_layer_norm_rows(
    const float* const input_rows,
    const float* const weight,
    const float* const bias,
    const double epsilon,
    const std::uint32_t column_count,
    float* const output_rows)
{
    mist::layer_norm_row(input_rows, weight, bias, epsilon, column_count, output_rows);
}
