#include <cstdint>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t group_warps = mist::group_expert_assignments_threads / mist::threads_per_warp;

struct ExpertAssignmentScan {
    const std::uint32_t* token_experts;
    std::uint32_t assignment_count;
    std::uint32_t expert;
};

__device__ unsigned int matching_lanes(const ExpertAssignmentScan scan, const std::uint32_t first_assignment)
{
    const std::uint32_t assignment = first_assignment + (threadIdx.x % mist::threads_per_warp);
    const bool matches = assignment < scan.assignment_count && scan.token_experts[assignment] == scan.expert;

    return __ballot_sync(mist::full_warp_mask, matches ? 1 : 0);
}

}

extern "C" __global__ void __launch_bounds__(mist::group_expert_assignments_threads) group_expert_assignments(
    const mist::TokenExperts<const std::uint32_t> token_experts,
    const mist::TokenCount token_count,
    const mist::ExpertsPerToken experts_per_token,
    const mist::ExpertCount expert_count,
    const mist::AssignmentTokens<std::uint32_t> assignment_tokens,
    const mist::AssignmentRows<std::uint32_t> assignment_rows,
    const mist::ExpertTileExperts<std::uint32_t> tile_experts,
    const mist::ExpertTileFirstRows<std::uint32_t> tile_first_rows,
    const mist::ExpertTileRowCounts<std::uint32_t> tile_row_counts,
    const mist::ExpertTileCount<std::uint32_t> tile_count)
{
    __shared__ std::uint32_t expert_row_counts[mist::max_expert_count];
    __shared__ std::uint32_t expert_first_rows[mist::max_expert_count];
    __shared__ std::uint32_t expert_first_tiles[mist::max_expert_count];
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t assignment_count = token_count.value * experts_per_token.value;

    for (std::uint32_t expert = warp; expert < expert_count.value; expert += group_warps) {
        std::uint32_t row_count = 0;

        for (std::uint32_t first_assignment = 0; first_assignment < assignment_count;
             first_assignment += mist::threads_per_warp) {
            row_count += static_cast<std::uint32_t>(
                __popc(matching_lanes(ExpertAssignmentScan {token_experts.elements, assignment_count, expert}, first_assignment)));
        }

        if (lane == 0U) {
            expert_row_counts[expert] = row_count;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0U) {
        std::uint32_t first_row = 0;
        std::uint32_t first_tile = 0;

        for (std::uint32_t expert = 0; expert < expert_count.value; ++expert) {
            expert_first_rows[expert] = first_row;
            expert_first_tiles[expert] = first_tile;
            first_row += expert_row_counts[expert];
            first_tile += (expert_row_counts[expert] + mist::projection_tile_rows - 1U) / mist::projection_tile_rows;
        }

        *tile_count.elements = first_tile;
    }

    __syncthreads();

    for (std::uint32_t expert = warp; expert < expert_count.value; expert += group_warps) {
        std::uint32_t row = expert_first_rows[expert];

        for (std::uint32_t first_assignment = 0; first_assignment < assignment_count;
             first_assignment += mist::threads_per_warp) {
            const unsigned int lanes =
                matching_lanes(ExpertAssignmentScan {token_experts.elements, assignment_count, expert}, first_assignment);

            if (((lanes >> lane) & 1U) != 0U) {
                const std::uint32_t assignment = first_assignment + lane;
                const std::uint32_t assigned_row =
                    row + static_cast<std::uint32_t>(__popc(lanes & ((1U << lane) - 1U)));

                assignment_tokens.elements[assigned_row] = assignment / experts_per_token.value;
                assignment_rows.elements[assignment] = assigned_row;
            }

            row += static_cast<std::uint32_t>(__popc(lanes));
        }

        const std::uint32_t row_count = expert_row_counts[expert];

        for (std::uint32_t expert_tile = lane; expert_tile * mist::projection_tile_rows < row_count;
             expert_tile += mist::threads_per_warp) {
            const std::uint32_t tile = expert_first_tiles[expert] + expert_tile;
            const std::uint32_t tile_first_row = expert_tile * mist::projection_tile_rows;

            tile_experts.elements[tile] = expert;
            tile_first_rows.elements[tile] = expert_first_rows[expert] + tile_first_row;
            tile_row_counts.elements[tile] = mist::lesser(mist::projection_tile_rows, row_count - tile_first_row);
        }
    }
}
