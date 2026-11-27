#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "layer_norm_row.cuh"

extern "C" __global__ void layer_norm_rows(
    const __nv_bfloat16* const input_rows,
    const float* const weight,
    const float* const bias,
    const double epsilon,
    const std::uint32_t column_count,
    float* const output_rows)
{
    mist::layer_norm_row(input_rows, weight, bias, epsilon, column_count, output_rows);
}
