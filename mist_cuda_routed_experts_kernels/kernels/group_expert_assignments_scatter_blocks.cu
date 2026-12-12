#include <cstdint>

#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>

#include "group_expert_assignments_multi_block.cuh"
#include "kernel_arguments.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t unassigned_lane_expert = mist::max_expert_count;

struct SameExpertWarpLanes {
    unsigned int lane_mask;
    std::uint32_t rank_among_lanes;
    bool leads;
};

__device__ SameExpertWarpLanes same_expert_warp_lanes(const std::uint32_t expert)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const unsigned int lane_mask = __match_any_sync(mist::full_warp_mask, expert);
    const unsigned int lower_lanes = (1U << lane) - 1U;

    return SameExpertWarpLanes {
        lane_mask,
        static_cast<std::uint32_t>(__popc(lane_mask & lower_lanes)),
        (lane_mask & lower_lanes) == 0U,
    };
}

}

extern "C" __global__ void __launch_bounds__(mist::multi_block_grouping_threads)
    group_expert_assignments_scatter_blocks(
        const mist::TokenExperts<const std::uint32_t> token_experts,
        const mist::TokenCount token_count,
        const mist::ExpertsPerToken experts_per_token,
        const mist::ExpertCount expert_count,
        const std::uint32_t* const block_offsets,
        const mist::GroupedRowTokenIndices<std::uint32_t> grouped_row_token_indices,
        const mist::AssignmentGroupedRowIndices<std::uint32_t> assignment_grouped_row_indices)
{
    cudaGridDependencySynchronize();

    __shared__ std::uint32_t expert_next_rows[mist::max_expert_count];
    __shared__ std::uint8_t pass_warp_expert_row_counts[mist::multi_block_grouping_warps][mist::max_expert_count];

    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t assignment_count = token_count.value * experts_per_token.value;
    const mist::BlockAssignmentRange range = mist::block_assignment_range(assignment_count);
    const std::uint32_t* const block_row = block_offsets + (static_cast<std::uint64_t>(blockIdx.x) * expert_count.value);

    for (std::uint32_t expert = threadIdx.x; expert < expert_count.value;
         expert += mist::multi_block_grouping_threads) {
        expert_next_rows[expert] = block_row[expert];

        for (auto& row_counts : pass_warp_expert_row_counts) {
            row_counts[expert] = 0U;
        }
    }

    __syncthreads();

    for (std::uint32_t pass_first = range.start; pass_first < range.end;
         pass_first += mist::multi_block_grouping_threads) {
        const std::uint32_t assignment = pass_first + threadIdx.x;
        const bool holds_assignment = assignment < range.end;
        const std::uint32_t expert = holds_assignment ? token_experts.elements[assignment] : unassigned_lane_expert;
        const SameExpertWarpLanes lanes = same_expert_warp_lanes(expert);
        const auto warp_expert_row_count = static_cast<std::uint32_t>(__popc(lanes.lane_mask));

        if (holds_assignment && lanes.leads) {
            pass_warp_expert_row_counts[warp][expert] = static_cast<std::uint8_t>(warp_expert_row_count);
        }

        __syncthreads();

        if (holds_assignment) {
            std::uint32_t row = expert_next_rows[expert] + lanes.rank_among_lanes;

            for (std::uint32_t earlier_warp = 0U; earlier_warp < warp; ++earlier_warp) {
                row += pass_warp_expert_row_counts[earlier_warp][expert];
            }

            grouped_row_token_indices.elements[row] = assignment / experts_per_token.value;
            assignment_grouped_row_indices.elements[assignment] = row;
        }

        __syncthreads();

        if (holds_assignment && lanes.leads) {
            atomicAdd(&expert_next_rows[expert], warp_expert_row_count);
            pass_warp_expert_row_counts[warp][expert] = 0U;
        }

        __syncthreads();
    }
}
