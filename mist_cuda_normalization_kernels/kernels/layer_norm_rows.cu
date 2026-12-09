#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "layer_norm_row.cuh"
#include "reductions.cuh"

extern "C" __global__ void layer_norm_rows(
    const __nv_bfloat16* const input_rows,
    const float* const weight,
    const float* const bias,
    const mist::Epsilon epsilon,
    const mist::ColumnCount column_count,
    float* const output_rows)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<double> warp_sums;

    mist::layer_norm_row(input_rows, weight, bias, epsilon, column_count, output_rows, warp_sums);
}
