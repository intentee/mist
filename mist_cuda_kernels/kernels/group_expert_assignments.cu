#include <cstdint>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t group_warps = mist::group_expert_assignments_threads / mist::threads_per_warp;

struct ExpertRowsAndTiles {
    std::uint32_t rows;
    std::uint32_t tiles;
};

static_assert(mist::max_expert_count <= mist::group_expert_assignments_threads);
static_assert(group_warps <= mist::threads_per_warp);

__device__ ExpertRowsAndTiles warp_inclusive_scan(const ExpertRowsAndTiles value)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    ExpertRowsAndTiles scanned = value;

    for (std::uint32_t offset = 1; offset < mist::threads_per_warp; offset *= 2) {
        const std::uint32_t lower_rows = __shfl_up_sync(mist::full_warp_mask, scanned.rows, offset);
        const std::uint32_t lower_tiles = __shfl_up_sync(mist::full_warp_mask, scanned.tiles, offset);

        if (lane >= offset) {
            scanned.rows += lower_rows;
            scanned.tiles += lower_tiles;
        }
    }

    return scanned;
}

__device__ ExpertRowsAndTiles block_inclusive_scan(
    const ExpertRowsAndTiles value,
    ExpertRowsAndTiles (&warp_totals)[group_warps])
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const ExpertRowsAndTiles warp_scanned = warp_inclusive_scan(value);

    if (lane + 1 == mist::threads_per_warp) {
        warp_totals[warp] = warp_scanned;
    }

    __syncthreads();

    if (warp == 0U) {
        const ExpertRowsAndTiles warp_total = lane < group_warps ? warp_totals[lane] : ExpertRowsAndTiles {0, 0};
        const ExpertRowsAndTiles scanned_warp_totals = warp_inclusive_scan(warp_total);

        if (lane < group_warps) {
            warp_totals[lane] = scanned_warp_totals;
        }
    }

    __syncthreads();

    const ExpertRowsAndTiles preceding_warps = warp == 0U ? ExpertRowsAndTiles {0, 0} : warp_totals[warp - 1];

    return ExpertRowsAndTiles {
        warp_scanned.rows + preceding_warps.rows,
        warp_scanned.tiles + preceding_warps.tiles,
    };
}

__device__ std::uint32_t expert_tile_count(const std::uint32_t expert_row_count)
{
    return (expert_row_count + mist::projection_tile_rows - 1U) / mist::projection_tile_rows;
}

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
    const mist::GroupedRowTokenIndices<std::uint32_t> grouped_row_token_indices,
    const mist::AssignmentGroupedRowIndices<std::uint32_t> assignment_grouped_row_indices,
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

    __shared__ ExpertRowsAndTiles warp_totals[group_warps];
    const std::uint32_t scanned_expert = threadIdx.x;
    const std::uint32_t scanned_expert_rows =
        scanned_expert < expert_count.value ? expert_row_counts[scanned_expert] : 0U;
    const ExpertRowsAndTiles through_scanned_expert = block_inclusive_scan(
        ExpertRowsAndTiles {scanned_expert_rows, expert_tile_count(scanned_expert_rows)}, warp_totals);

    if (scanned_expert < expert_count.value) {
        expert_first_rows[scanned_expert] = through_scanned_expert.rows - scanned_expert_rows;
        expert_first_tiles[scanned_expert] = through_scanned_expert.tiles - expert_tile_count(scanned_expert_rows);
    }

    if (scanned_expert + 1 == mist::group_expert_assignments_threads) {
        *tile_count.elements = through_scanned_expert.tiles;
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

                grouped_row_token_indices.elements[assigned_row] = assignment / experts_per_token.value;
                assignment_grouped_row_indices.elements[assignment] = assigned_row;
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
