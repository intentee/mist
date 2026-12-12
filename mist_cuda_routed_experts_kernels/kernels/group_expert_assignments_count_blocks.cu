#include <cstdint>

#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>

#include "group_expert_assignments_multi_block.cuh"
#include "kernel_arguments.cuh"
#include "mixture_of_experts.cuh"

extern "C" __global__ void __launch_bounds__(mist::multi_block_grouping_threads)
    group_expert_assignments_count_blocks(
        const mist::TokenExperts<const std::uint32_t> token_experts,
        const mist::TokenCount token_count,
        const mist::ExpertsPerToken experts_per_token,
        const mist::ExpertCount expert_count,
        std::uint32_t* const block_histograms)
{
    cudaGridDependencySynchronize();

    __shared__ std::uint32_t expert_row_counts[mist::max_expert_count];
    const std::uint32_t assignment_count = token_count.value * experts_per_token.value;
    const mist::BlockAssignmentRange range = mist::block_assignment_range(assignment_count);

    for (std::uint32_t expert = threadIdx.x; expert < expert_count.value;
         expert += mist::multi_block_grouping_threads) {
        expert_row_counts[expert] = 0U;
    }

    __syncthreads();

    for (std::uint32_t assignment = range.start + threadIdx.x; assignment < range.end;
         assignment += mist::multi_block_grouping_threads) {
        const std::uint32_t expert = token_experts.elements[assignment];

        if (expert >= expert_count.value) {
            __trap();
        }

        atomicAdd(&expert_row_counts[expert], 1U);
    }

    __syncthreads();

    std::uint32_t* const block_row = block_histograms + (static_cast<std::uint64_t>(blockIdx.x) * expert_count.value);

    for (std::uint32_t expert = threadIdx.x; expert < expert_count.value;
         expert += mist::multi_block_grouping_threads) {
        block_row[expert] = expert_row_counts[expert];
    }
}
