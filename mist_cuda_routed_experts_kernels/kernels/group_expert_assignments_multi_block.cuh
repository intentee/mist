#ifndef MIST_GROUP_EXPERT_ASSIGNMENTS_MULTI_BLOCK_CUH
#define MIST_GROUP_EXPERT_ASSIGNMENTS_MULTI_BLOCK_CUH

#include <cstdint>

#include "lesser.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t multi_block_grouping_threads = 512U;
constexpr std::uint32_t multi_block_grouping_warps = multi_block_grouping_threads / threads_per_warp;
constexpr std::uint32_t multi_block_grouping_max_blocks = 16U;

struct BlockAssignmentRange {
    std::uint32_t start;
    std::uint32_t end;
};

__device__ inline BlockAssignmentRange block_assignment_range(const std::uint32_t assignment_count)
{
    const std::uint32_t chunk_size = (assignment_count + gridDim.x - 1U) / gridDim.x;
    const std::uint32_t start = lesser(blockIdx.x * chunk_size, assignment_count);
    const std::uint32_t end = lesser(start + chunk_size, assignment_count);

    return BlockAssignmentRange {start, end};
}

}

#endif
