#include <cstdint>

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = 1U << 31U;

extern "C" __global__ void dynamic_shared_memory_bytes_past_an_attribute_value() {}
