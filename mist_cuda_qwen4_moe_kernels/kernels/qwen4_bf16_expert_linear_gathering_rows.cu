#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_moe_arguments.cuh"
#include "reductions.cuh"

extern "C" __global__ void qwen4_bf16_expert_linear_gathering_rows(
    const mist::Qwen4Bf16ExpertInputRows<const __nv_bfloat16> token_input_rows,
    const mist::GroupedRowTokenIndices<const std::uint32_t> grouped_row_token_indices,
    const mist::Qwen4Bf16ExpertWeights<const __nv_bfloat16> expert_weights,
    const mist::ExpertTileExperts<const std::uint32_t> tile_experts,
    const mist::ExpertTileFirstRows<const std::uint32_t> tile_first_rows,
    const mist::ExpertTileRowCounts<const std::uint32_t> tile_row_counts,
    const mist::ExpertTileCount<const std::uint32_t> tile_count,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount output_column_count,
    const mist::ExpertOutputRows<__nv_bfloat16> output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t output_column = (blockIdx.y * mist::qwen4_moe_bf16_col_block) + warp;

    if (tile >= *tile_count.elements || output_column >= output_column_count.value) {
        return;
    }

    const mist::Qwen4Bf16ExpertProjectionShape shape {input_column_count.value, output_column_count.value};
    const mist::Qwen4Bf16ExpertTileHeader header {
        tile_experts.elements[tile],
        tile_first_rows.elements[tile],
        tile_row_counts.elements[tile],
        output_column,
    };

    mist::run_qwen4_bf16_expert_tile(
        [&](const std::uint32_t grouped_row) {
            const std::uint32_t token = grouped_row_token_indices.elements[grouped_row];
            return token_input_rows.elements + (static_cast<std::uint64_t>(token) * input_column_count.value);
        },
        expert_weights.elements,
        shape,
        header,
        output_rows.elements);
}
