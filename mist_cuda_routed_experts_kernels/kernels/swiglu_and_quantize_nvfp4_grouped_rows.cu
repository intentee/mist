#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"
#include "swiglu_nvfp4_block.cuh"

extern "C" __global__ void swiglu_and_quantize_nvfp4_grouped_rows(
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const mist::GateTokenRowColumnCount gate_token_row_column_count,
    const mist::FirstGateColumn first_gate_column,
    const mist::UpRows<const __nv_bfloat16> up_rows,
    const mist::UpTokenRowColumnCount up_token_row_column_count,
    const mist::FirstUpColumn first_up_column,
    const mist::ColumnCount column_count,
    const mist::Nvfp4InputGlobalScale* const expert_down_input_global_scales,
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
        expert_down_input_global_scales[tile_experts.elements[blockIdx.x]];
    const std::uint32_t blocks_per_row = column_count.value / mist::nvfp4_elements_per_block;
    const std::uint64_t first_row = tile_first_rows.elements[blockIdx.x];
    const std::uint32_t tile_block_count = tile_row_counts.elements[blockIdx.x] * blocks_per_row;
    const mist::GateAndUpColumns columns {
        gate_rows.elements,
        gate_token_row_column_count.value,
        first_gate_column.value,
        up_rows.elements,
        up_token_row_column_count.value,
        first_up_column.value,
    };

    for (std::uint32_t tile_block = (blockIdx.y * blockDim.x) + threadIdx.x; tile_block < tile_block_count;
         tile_block += gridDim.y * blockDim.x) {
        const std::uint64_t row = first_row + (tile_block / blocks_per_row);
        const std::uint32_t block_in_row = tile_block % blocks_per_row;
        const std::uint64_t block = (row * blocks_per_row) + block_in_row;
        mist::Nvfp4BlockInputs swiglu_values;

        mist::swiglu_block_values(
            columns,
            mist::RowBlockColumns {row, static_cast<std::uint64_t>(block_in_row) * mist::nvfp4_elements_per_block},
            swiglu_values);
        mist::quantize_nvfp4_block_values(
            swiglu_values,
            input_global_scale,
            packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
            block_scale_rows[block]);
    }
}
