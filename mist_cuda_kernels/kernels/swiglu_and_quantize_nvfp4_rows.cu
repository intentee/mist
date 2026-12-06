#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"
#include "swiglu_nvfp4_block.cuh"

extern "C" __global__ void swiglu_and_quantize_nvfp4_rows(
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const mist::GateTokenRowColumnCount gate_token_row_column_count,
    const mist::FirstGateColumn first_gate_column,
    const mist::UpRows<const __nv_bfloat16> up_rows,
    const mist::UpTokenRowColumnCount up_token_row_column_count,
    const mist::FirstUpColumn first_up_column,
    const mist::RowCount row_count,
    const mist::ColumnCount column_count,
    const mist::Nvfp4InputGlobalScale* const input_global_scale,
    std::uint8_t* const packed_code_rows,
    __nv_fp8_e4m3* const block_scale_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t blocks_per_row = column_count.value / mist::nvfp4_elements_per_block;
    const std::uint64_t block_count = static_cast<std::uint64_t>(row_count.value) * blocks_per_row;
    const std::uint64_t block = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (block >= block_count) {
        return;
    }

    mist::Nvfp4BlockInputs swiglu_values;

    mist::swiglu_block_values(
        mist::GateAndUpColumns {
            gate_rows.elements,
            gate_token_row_column_count.value,
            first_gate_column.value,
            up_rows.elements,
            up_token_row_column_count.value,
            first_up_column.value,
        },
        mist::RowBlockColumns {block / blocks_per_row, (block % blocks_per_row) * mist::nvfp4_elements_per_block},
        swiglu_values);
    mist::quantize_nvfp4_block_values(
        swiglu_values,
        *input_global_scale,
        packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
        block_scale_rows[block]);
}
