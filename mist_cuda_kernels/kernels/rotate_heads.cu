#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"

extern "C" __global__ void rotate_heads(
    __nv_bfloat16* const heads,
    const std::uint32_t* const positions,
    const double* const inverse_frequencies,
    const mist::HeadColumnCount head_column_count,
    const mist::RotatedPairCount rotated_pair_count)
{
    cudaGridDependencySynchronize();

    const std::uint64_t head_offset =
        ((static_cast<std::uint64_t>(blockIdx.x) * gridDim.y) + blockIdx.y) * head_column_count.value;
    const std::uint64_t first_column = head_offset + threadIdx.x;
    const std::uint64_t second_column = first_column + rotated_pair_count.value;
    const double angle =
        __dmul_rn(static_cast<double>(positions[blockIdx.x]), inverse_frequencies[threadIdx.x]);
    double sine = 0.0;
    double cosine = 0.0;

    sincos(angle, &sine, &cosine);

    const auto first = static_cast<double>(__bfloat162float(heads[first_column]));
    const auto second = static_cast<double>(__bfloat162float(heads[second_column]));

    heads[first_column] =
        __double2bfloat16(__dsub_rn(__dmul_rn(first, cosine), __dmul_rn(second, sine)));
    heads[second_column] =
        __double2bfloat16(__dadd_rn(__dmul_rn(second, cosine), __dmul_rn(first, sine)));
}
