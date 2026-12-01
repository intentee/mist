#ifndef MIST_SWIGLU_NVFP4_BLOCK_CUH
#define MIST_SWIGLU_NVFP4_BLOCK_CUH

#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <vector_types.h>

#include "activations.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"

namespace mist {

struct GateAndUpColumns {
    const __nv_bfloat16* gate_rows;
    std::uint32_t gate_token_row_column_count;
    std::uint32_t first_gate_column;
    const __nv_bfloat16* up_rows;
    std::uint32_t up_token_row_column_count;
    std::uint32_t first_up_column;
};

struct RowBlockColumns {
    std::uint64_t row;
    std::uint64_t first_column;
};

__device__ inline void load_block_elements(const __nv_bfloat16* const first_element, Nvfp4BlockInputs& elements)
{
    std::memcpy(&elements, __builtin_assume_aligned(first_element, sizeof(uint4)), sizeof(Nvfp4BlockInputs));
}

__device__ inline void swiglu_block_values(
    const GateAndUpColumns& columns,
    const RowBlockColumns block,
    Nvfp4BlockInputs& swiglu_values)
{
    Nvfp4BlockInputs gate_values;
    Nvfp4BlockInputs up_values;

    load_block_elements(
        columns.gate_rows + (block.row * columns.gate_token_row_column_count) + columns.first_gate_column
            + block.first_column,
        gate_values);
    load_block_elements(
        columns.up_rows + (block.row * columns.up_token_row_column_count) + columns.first_up_column
            + block.first_column,
        up_values);

#pragma unroll
    for (std::uint32_t column_in_block = 0; column_in_block < nvfp4_elements_per_block; ++column_in_block) {
        swiglu_values[column_in_block] = swiglu(SwigluInputs {gate_values[column_in_block], up_values[column_in_block]});
    }
}

}

#endif
