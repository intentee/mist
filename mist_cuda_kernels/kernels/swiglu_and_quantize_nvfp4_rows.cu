#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>
#include <vector_types.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"

namespace {

__device__ void load_block_elements(const __nv_bfloat16* const first_element, mist::Nvfp4BlockInputs& elements)
{
    std::memcpy(&elements, __builtin_assume_aligned(first_element, sizeof(uint4)), sizeof(mist::Nvfp4BlockInputs));
}

}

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
    __nv_fp8_e4m3* const block_scale_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t blocks_per_row = column_count.value / mist::nvfp4_elements_per_block;
    const std::uint64_t block_count = static_cast<std::uint64_t>(row_count.value) * blocks_per_row;
    const std::uint64_t block = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (block >= block_count) {
        return;
    }

    const std::uint64_t row = block / blocks_per_row;
    const std::uint64_t first_column = (block % blocks_per_row) * mist::nvfp4_elements_per_block;
    mist::Nvfp4BlockInputs gate_values;
    mist::Nvfp4BlockInputs up_values;
    mist::Nvfp4BlockInputs swiglu_values;

    load_block_elements(
        gate_rows.elements + (row * gate_token_row_column_count.value) + first_gate_column.value + first_column,
        gate_values);
    load_block_elements(
        up_rows.elements + (row * up_token_row_column_count.value) + first_up_column.value + first_column, up_values);

#pragma unroll
    for (std::uint32_t column_in_block = 0; column_in_block < mist::nvfp4_elements_per_block; ++column_in_block) {
        swiglu_values[column_in_block] =
            mist::swiglu(mist::SwigluInputs {gate_values[column_in_block], up_values[column_in_block]});
    }

    mist::quantize_nvfp4_block_values(
        swiglu_values,
        *input_global_scale,
        packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
        block_scale_rows[block]);
}
