#ifndef MIST_MULTIPROCESSOR_OCCUPANCY_CUH
#define MIST_MULTIPROCESSOR_OCCUPANCY_CUH

#include <cstddef>
#include <cstdint>

namespace mist {

/// Blocks one multiprocessor holds when each needs this much shared memory: the minimum-blocks launch bound that tells ptxas the
/// occupancy it allocates registers for.
__host__ __device__ constexpr std::uint32_t multiprocessor_blocks_by_shared_memory(const std::size_t block_shared_memory_bytes)
{
    return static_cast<std::uint32_t>(
        MIST_SHARED_MEMORY_BYTES_PER_MULTIPROCESSOR / (block_shared_memory_bytes + MIST_RESERVED_SHARED_MEMORY_BYTES_PER_BLOCK));
}

}

#endif
