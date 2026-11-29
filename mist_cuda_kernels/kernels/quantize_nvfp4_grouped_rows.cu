#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"

extern "C" __global__ void quantize_nvfp4_grouped_rows(
    const __nv_bfloat16* const input_rows,
    const mist::ColumnCount column_count,
    const mist::Nvfp4InputGlobalScale* const expert_input_global_scales,
    const mist::ExpertTileExperts<const std::uint32_t> tile_experts,
    const mist::ExpertTileFirstRows<const std::uint32_t> tile_first_rows,
    const mist::ExpertTileRowCounts<const std::uint32_t> tile_row_counts,
    const mist::ExpertTileCount<const std::uint32_t> tile_count,
    std::uint8_t* const packed_code_rows,
    __nv_fp8_e4m3* const block_scale_rows)
{
    cudaGridDependencySynchronize();

    if (blockIdx.x >= *tile_count.elements) {
        return;
    }

    const mist::Nvfp4InputGlobalScale input_global_scale =
        expert_input_global_scales[tile_experts.elements[blockIdx.x]];
    const std::uint32_t blocks_per_row = column_count.value / mist::nvfp4_elements_per_block;
    const std::uint64_t first_block = static_cast<std::uint64_t>(tile_first_rows.elements[blockIdx.x]) * blocks_per_row;
    const std::uint32_t tile_block_count = tile_row_counts.elements[blockIdx.x] * blocks_per_row;

    for (std::uint32_t tile_block = threadIdx.x; tile_block < tile_block_count; tile_block += blockDim.x) {
        const std::uint64_t block = first_block + tile_block;

        mist::quantize_nvfp4_block(
            input_rows + (block * mist::nvfp4_elements_per_block),
            input_global_scale,
            packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
            block_scale_rows[block]);
    }
}
