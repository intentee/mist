#include <cstdint>

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = 1U << 20U;

extern "C" __global__ void dynamic_shared_memory_bytes_past_the_device() {}
