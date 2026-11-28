#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void swiglu_rows(
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const mist::GateTokenRowColumnCount gate_token_row_column_count,
    const mist::FirstGateColumn first_gate_column,
    const mist::UpRows<const __nv_bfloat16> up_rows,
    const mist::UpTokenRowColumnCount up_token_row_column_count,
    const mist::FirstUpColumn first_up_column,
    const mist::ColumnCount column_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint64_t row = blockIdx.x;
    const std::uint64_t gate_offset = (row * gate_token_row_column_count.value) + first_gate_column.value;
    const std::uint64_t up_offset = (row * up_token_row_column_count.value) + first_up_column.value;
    const std::uint64_t output_offset = row * column_count.value;
    const std::uint32_t column = (blockIdx.y * blockDim.x) + threadIdx.x;

    if (column >= column_count.value) {
        return;
    }

    const float gate_value = __bfloat162float(gate_rows.elements[gate_offset + column]);

    output_rows[output_offset + column] = __float2bfloat16_rn(__fmul_rn(
        __fmul_rn(gate_value, mist::sigmoid(gate_value)),
        __bfloat162float(up_rows.elements[up_offset + column])));
}
