#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "activations.cuh"

extern "C" __global__ void swiglu_elements(
    const __nv_bfloat16* const gate,
    const __nv_bfloat16* const up,
    const std::uint32_t element_count,
    __nv_bfloat16* const output)
{
    const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= element_count) {
        return;
    }

    const float gate_value = __bfloat162float(gate[index]);

    output[index] = __float2bfloat16_rn(__fmul_rn(
        __fmul_rn(gate_value, mist::sigmoid(gate_value)),
        __bfloat162float(up[index])));
}
