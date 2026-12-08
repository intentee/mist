#include <cstdint>

#include <cuda_device_runtime_api.h>

extern "C" __global__ void round_doubles_to_floats(
    const double* const doubles,
    const std::uint32_t element_count,
    float* const floats)
{
    cudaGridDependencySynchronize();

    const std::uint64_t index = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (index >= element_count) {
        return;
    }

    floats[index] = __double2float_rn(doubles[index]);
}
