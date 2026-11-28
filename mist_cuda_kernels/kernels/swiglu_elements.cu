#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "activations.cuh"

extern "C" __global__ void swiglu_elements(
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const mist::UpRows<const __nv_bfloat16> up_rows,
    const std::uint32_t element_count,
    __nv_bfloat16* const output)
{
    cudaGridDependencySynchronize();

    const std::uint64_t index = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (index >= element_count) {
        return;
    }

    const float gate_value = __bfloat162float(gate_rows.elements[index]);

    output[index] = __float2bfloat16_rn(__fmul_rn(
        __fmul_rn(gate_value, mist::sigmoid(gate_value)),
        __bfloat162float(up_rows.elements[index])));
}
