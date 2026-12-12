#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "group_expert_assignments_multi_block.cuh"
#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t scan_block_warps = mist::group_expert_assignments_threads / mist::threads_per_warp;

struct MultiBlockCount {
    std::uint32_t value;
};

struct ExpertGroupingScanCounts {
    std::uint32_t grouped_row_count;
    std::uint32_t tile_count;
};

__device__ ExpertGroupingScanCounts warp_inclusive_scan(const ExpertGroupingScanCounts value)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    ExpertGroupingScanCounts scanned = value;

    for (std::uint32_t offset = 1U; offset < mist::threads_per_warp; offset *= 2U) {
        const std::uint32_t lower_rows = __shfl_up_sync(mist::full_warp_mask, scanned.grouped_row_count, offset);
        const std::uint32_t lower_tiles = __shfl_up_sync(mist::full_warp_mask, scanned.tile_count, offset);

        if (lane >= offset) {
            scanned.grouped_row_count += lower_rows;
            scanned.tile_count += lower_tiles;
        }
    }

    return scanned;
}

__device__ ExpertGroupingScanCounts block_inclusive_scan(
    const ExpertGroupingScanCounts value,
    ExpertGroupingScanCounts (&warp_totals)[scan_block_warps])
{
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const ExpertGroupingScanCounts warp_scanned = warp_inclusive_scan(value);

    if (lane + 1U == mist::threads_per_warp) {
        warp_totals[warp] = warp_scanned;
    }

    __syncthreads();

    if (warp == 0U) {
        const ExpertGroupingScanCounts warp_total =
            lane < scan_block_warps ? warp_totals[lane] : ExpertGroupingScanCounts {0U, 0U};
        const ExpertGroupingScanCounts scanned_warp_totals = warp_inclusive_scan(warp_total);

        if (lane < scan_block_warps) {
            warp_totals[lane] = scanned_warp_totals;
        }
    }

    __syncthreads();

    const ExpertGroupingScanCounts preceding_warps =
        warp == 0U ? ExpertGroupingScanCounts {0U, 0U} : warp_totals[warp - 1U];

    return ExpertGroupingScanCounts {
        warp_scanned.grouped_row_count + preceding_warps.grouped_row_count,
        warp_scanned.tile_count + preceding_warps.tile_count,
    };
}

__device__ std::uint32_t expert_tile_count(const std::uint32_t expert_row_count)
{
    return (expert_row_count + mist::nvfp4_expert_tile_rows - 1U) / mist::nvfp4_expert_tile_rows;
}

}

extern "C" __global__ void __launch_bounds__(mist::group_expert_assignments_threads)
    group_expert_assignments_scan_blocks(
        std::uint32_t* const block_histograms,
        const MultiBlockCount block_count,
        const mist::ExpertCount expert_count,
        const mist::ExpertTileExperts<std::uint32_t> tile_experts,
        const mist::ExpertTileFirstRows<std::uint32_t> tile_first_rows,
        const mist::ExpertTileRowCounts<std::uint32_t> tile_row_counts,
        const mist::ExpertTileCount<std::uint32_t> tile_count)
{
    cudaGridDependencySynchronize();

    __shared__ std::uint32_t expert_row_counts[mist::max_expert_count];
    __shared__ std::uint32_t expert_first_rows[mist::max_expert_count];
    __shared__ std::uint32_t expert_first_tiles[mist::max_expert_count];
    __shared__ ExpertGroupingScanCounts warp_totals[scan_block_warps];

    const std::uint32_t expert = threadIdx.x;
    std::uint32_t local_offsets[mist::multi_block_grouping_max_blocks] {};
    std::uint32_t expert_total = 0U;

    if (expert < expert_count.value) {
        for (std::uint32_t block = 0U; block < block_count.value; ++block) {
            local_offsets[block] = expert_total;
            expert_total += block_histograms[(static_cast<std::uint64_t>(block) * expert_count.value) + expert];
        }
    }

    const std::uint32_t expert_tiles = expert_tile_count(expert_total);
    const ExpertGroupingScanCounts through_expert =
        block_inclusive_scan(ExpertGroupingScanCounts {expert_total, expert_tiles}, warp_totals);

    if (expert < expert_count.value) {
        const std::uint32_t global_base = through_expert.grouped_row_count - expert_total;
        expert_row_counts[expert] = expert_total;
        expert_first_rows[expert] = global_base;
        expert_first_tiles[expert] = through_expert.tile_count - expert_tiles;

        for (std::uint32_t block = 0U; block < block_count.value; ++block) {
            block_histograms[(static_cast<std::uint64_t>(block) * expert_count.value) + expert] =
                global_base + local_offsets[block];
        }
    }

    if (expert + 1U == mist::group_expert_assignments_threads) {
        *tile_count.elements = through_expert.tile_count;
    }

    __syncthreads();

    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

    for (std::uint32_t tile_expert = warp; tile_expert < expert_count.value; tile_expert += scan_block_warps) {
        const std::uint32_t rows = expert_row_counts[tile_expert];
        const std::uint32_t first_row = expert_first_rows[tile_expert];
        const std::uint32_t first_tile = expert_first_tiles[tile_expert];

        for (std::uint32_t expert_tile = lane; expert_tile * mist::nvfp4_expert_tile_rows < rows;
             expert_tile += mist::threads_per_warp) {
            const std::uint32_t tile = first_tile + expert_tile;
            const std::uint32_t tile_first_row = expert_tile * mist::nvfp4_expert_tile_rows;

            tile_experts.elements[tile] = tile_expert;
            tile_first_rows.elements[tile] = first_row + tile_first_row;
            tile_row_counts.elements[tile] = mist::lesser(mist::nvfp4_expert_tile_rows, rows - tile_first_row);
        }
    }
}
