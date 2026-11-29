#include <cstdint>
#include <limits>

#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t block_warps = mist::group_expert_assignments_threads / mist::threads_per_warp;

struct ExpertGroupingCounts {
    std::uint32_t grouped_row_count;
    std::uint32_t tile_count;
};

static_assert(mist::max_expert_count <= mist::group_expert_assignments_threads);
static_assert(block_warps <= mist::threads_per_warp);
static_assert(mist::threads_per_warp <= std::numeric_limits<std::uint8_t>::max());

__device__ ExpertGroupingCounts warp_inclusive_scan(const ExpertGroupingCounts value)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    ExpertGroupingCounts scanned = value;

    for (std::uint32_t offset = 1; offset < mist::threads_per_warp; offset *= 2) {
        const std::uint32_t lower_rows = __shfl_up_sync(mist::full_warp_mask, scanned.grouped_row_count, offset);
        const std::uint32_t lower_tiles = __shfl_up_sync(mist::full_warp_mask, scanned.tile_count, offset);

        if (lane >= offset) {
            scanned.grouped_row_count += lower_rows;
            scanned.tile_count += lower_tiles;
        }
    }

    return scanned;
}

__device__ ExpertGroupingCounts block_inclusive_scan(
    const ExpertGroupingCounts value,
    ExpertGroupingCounts (&warp_totals)[block_warps])
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const ExpertGroupingCounts warp_scanned = warp_inclusive_scan(value);

    if (lane + 1 == mist::threads_per_warp) {
        warp_totals[warp] = warp_scanned;
    }

    __syncthreads();

    if (warp == 0U) {
        const ExpertGroupingCounts warp_total = lane < block_warps ? warp_totals[lane] : ExpertGroupingCounts {0, 0};
        const ExpertGroupingCounts scanned_warp_totals = warp_inclusive_scan(warp_total);

        if (lane < block_warps) {
            warp_totals[lane] = scanned_warp_totals;
        }
    }

    __syncthreads();

    const ExpertGroupingCounts preceding_warps = warp == 0U ? ExpertGroupingCounts {0, 0} : warp_totals[warp - 1];

    return ExpertGroupingCounts {
        warp_scanned.grouped_row_count + preceding_warps.grouped_row_count,
        warp_scanned.tile_count + preceding_warps.tile_count,
    };
}

__device__ std::uint32_t expert_tile_count(const std::uint32_t expert_row_count)
{
    return (expert_row_count + mist::nvfp4_expert_tile_rows - 1U) / mist::nvfp4_expert_tile_rows;
}

constexpr std::uint32_t unassigned_lane_expert = mist::max_expert_count;

struct SameExpertLanes {
    unsigned int lane_mask;
    std::uint32_t rank_among_lanes;
    bool leads;
};

__device__ SameExpertLanes same_expert_lanes(const std::uint32_t expert)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const unsigned int lane_mask = __match_any_sync(mist::full_warp_mask, expert);
    const unsigned int lower_lanes = (1U << lane) - 1U;

    return SameExpertLanes {
        lane_mask,
        static_cast<std::uint32_t>(__popc(lane_mask & lower_lanes)),
        (lane_mask & lower_lanes) == 0U,
    };
}

struct ExpertRowCountsInput {
    const std::uint32_t* token_experts;
    std::uint32_t assignment_count;
    std::uint32_t expert_count;
};

__device__ void count_expert_rows(
    const ExpertRowCountsInput input,
    std::uint32_t (&expert_row_counts)[mist::max_expert_count])
{
    for (std::uint32_t assignment = threadIdx.x; assignment < input.assignment_count;
         assignment += mist::group_expert_assignments_threads) {
        const std::uint32_t expert = input.token_experts[assignment];

        if (expert >= input.expert_count) {
            __trap();
        }

        atomicAdd(&expert_row_counts[expert], 1U);
    }
}

struct ExpertTileOutputs {
    std::uint32_t* tile_experts;
    std::uint32_t* tile_first_rows;
    std::uint32_t* tile_row_counts;
};

struct ExpertRows {
    std::uint32_t expert;
    std::uint32_t first_row;
    std::uint32_t row_count;
    std::uint32_t first_tile;
};

__device__ void write_expert_tiles(const ExpertRows rows, const ExpertTileOutputs outputs)
{
    for (std::uint32_t expert_tile = threadIdx.x % mist::threads_per_warp;
         expert_tile * mist::nvfp4_expert_tile_rows < rows.row_count;
         expert_tile += mist::threads_per_warp) {
        const std::uint32_t tile = rows.first_tile + expert_tile;
        const std::uint32_t tile_first_row = expert_tile * mist::nvfp4_expert_tile_rows;

        outputs.tile_experts[tile] = rows.expert;
        outputs.tile_first_rows[tile] = rows.first_row + tile_first_row;
        outputs.tile_row_counts[tile] = mist::lesser(mist::nvfp4_expert_tile_rows, rows.row_count - tile_first_row);
    }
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
    cudaGridDependencySynchronize();

    __shared__ std::uint32_t expert_row_counts[mist::max_expert_count];
    __shared__ std::uint32_t expert_next_rows[mist::max_expert_count];
    __shared__ std::uint32_t expert_first_tiles[mist::max_expert_count];
    __shared__ std::uint8_t pass_warp_expert_row_counts[block_warps][mist::max_expert_count];
    __shared__ ExpertGroupingCounts warp_totals[block_warps];
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t assignment_count = token_count.value * experts_per_token.value;

    for (std::uint32_t expert = threadIdx.x; expert < expert_count.value;
         expert += mist::group_expert_assignments_threads) {
        expert_row_counts[expert] = 0U;

        for (auto& row_counts : pass_warp_expert_row_counts) {
            row_counts[expert] = 0U;
        }
    }

    __syncthreads();

    count_expert_rows(ExpertRowCountsInput {token_experts.elements, assignment_count, expert_count.value}, expert_row_counts);

    __syncthreads();

    const std::uint32_t scanned_expert = threadIdx.x;
    const std::uint32_t scanned_expert_rows =
        scanned_expert < expert_count.value ? expert_row_counts[scanned_expert] : 0U;
    const ExpertGroupingCounts through_scanned_expert = block_inclusive_scan(
        ExpertGroupingCounts {scanned_expert_rows, expert_tile_count(scanned_expert_rows)}, warp_totals);

    if (scanned_expert < expert_count.value) {
        expert_next_rows[scanned_expert] = through_scanned_expert.grouped_row_count - scanned_expert_rows;
        expert_first_tiles[scanned_expert] = through_scanned_expert.tile_count - expert_tile_count(scanned_expert_rows);
    }

    if (scanned_expert + 1 == mist::group_expert_assignments_threads) {
        *tile_count.elements = through_scanned_expert.tile_count;
    }

    __syncthreads();

    for (std::uint32_t pass_first_assignment = 0; pass_first_assignment < assignment_count;
         pass_first_assignment += mist::group_expert_assignments_threads) {
        const std::uint32_t assignment = pass_first_assignment + threadIdx.x;
        const bool holds_assignment = assignment < assignment_count;
        const std::uint32_t expert = holds_assignment ? token_experts.elements[assignment] : unassigned_lane_expert;
        const SameExpertLanes lanes = same_expert_lanes(expert);
        const auto warp_expert_row_count = static_cast<std::uint32_t>(__popc(lanes.lane_mask));

        if (holds_assignment && lanes.leads) {
            pass_warp_expert_row_counts[warp][expert] = static_cast<std::uint8_t>(warp_expert_row_count);
        }

        __syncthreads();

        if (holds_assignment) {
            std::uint32_t row = expert_next_rows[expert] + lanes.rank_among_lanes;

            for (std::uint32_t earlier_warp = 0; earlier_warp < warp; ++earlier_warp) {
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

    for (std::uint32_t expert = warp; expert < expert_count.value; expert += block_warps) {
        const std::uint32_t row_count = expert_row_counts[expert];

        write_expert_tiles(
            ExpertRows {expert, expert_next_rows[expert] - row_count, row_count, expert_first_tiles[expert]},
            ExpertTileOutputs {tile_experts.elements, tile_first_rows.elements, tile_row_counts.elements});
    }
}
