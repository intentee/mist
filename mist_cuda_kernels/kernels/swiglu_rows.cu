#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"

namespace {

static_assert(sizeof(uint4) == MIST_PROJECTION_TILE_VECTOR_LOAD_BYTES);

constexpr std::uint32_t bf16_elements_per_vector_load = sizeof(uint4) / sizeof(__nv_bfloat16);

using RowSegment = __nv_bfloat16[bf16_elements_per_vector_load];

__device__ void load_row_segment(const __nv_bfloat16* const first_element, RowSegment& segment)
{
    std::memcpy(&segment, __builtin_assume_aligned(first_element, sizeof(uint4)), sizeof(RowSegment));
}

}

extern "C" __global__ void swiglu_rows(
    const mist::GateRows<const __nv_bfloat16> gate_rows,
    const mist::GateTokenRowColumnCount gate_token_row_column_count,
    const mist::FirstGateColumn first_gate_column,
    const mist::UpRows<const __nv_bfloat16> up_rows,
    const mist::UpTokenRowColumnCount up_token_row_column_count,
    const mist::FirstUpColumn first_up_column,
    const mist::ColumnCount column_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint64_t row = blockIdx.x;
    const std::uint32_t first_column = ((blockIdx.y * blockDim.x) + threadIdx.x) * bf16_elements_per_vector_load;

    if (first_column >= column_count.value) {
        return;
    }

    RowSegment gate_values;
    RowSegment up_values;
    RowSegment outputs;

    load_row_segment(
        gate_rows.elements + (row * gate_token_row_column_count.value) + first_gate_column.value + first_column,
        gate_values);
    load_row_segment(
        up_rows.elements + (row * up_token_row_column_count.value) + first_up_column.value + first_column, up_values);

#pragma unroll
    for (std::uint32_t column_in_segment = 0; column_in_segment < bf16_elements_per_vector_load; ++column_in_segment) {
        outputs[column_in_segment] =
            mist::swiglu(mist::SwigluInputs {gate_values[column_in_segment], up_values[column_in_segment]});
    }

    std::memcpy(
        __builtin_assume_aligned(output_rows + (row * column_count.value) + first_column, sizeof(uint4)),
        &outputs,
        sizeof(RowSegment));
}
