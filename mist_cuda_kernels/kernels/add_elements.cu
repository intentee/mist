#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

extern "C" __global__ void add_elements(
    const __nv_bfloat16* const left,
    const __nv_bfloat16* const right,
    const std::uint32_t element_count,
    __nv_bfloat16* const output)
{
    const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= element_count) {
        return;
    }

    output[index] = __double2bfloat16(__dadd_rn(
        static_cast<double>(__bfloat162float(left[index])),
        static_cast<double>(__bfloat162float(right[index]))));
}
