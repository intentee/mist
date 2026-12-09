#include <cstdint>

extern "C" __device__ const std::uint64_t dynamic_shared_memory_bytes = 1024U;

extern "C" __global__ void dynamic_shared_memory_bytes_stored_in_eight_bytes() {}
