#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"

extern "C" __global__ void sigmoid_gate_elements(
    const __nv_bfloat16* const values,
    const __nv_bfloat16* const gates,
    const std::uint32_t element_count,
    __nv_bfloat16* const output)
{
    cudaGridDependencySynchronize();

    const std::uint64_t index = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (index >= element_count) {
        return;
    }

    output[index] = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(values[index]), mist::sigmoid(__bfloat162float(gates[index]))));
}
