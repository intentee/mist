#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "linear_scale_silu_epilogue.cuh"

namespace {

constexpr std::uint32_t reduce_block_threads = 256U;

struct SplitKCount {
    std::uint32_t value;
};

}

extern "C" __global__ void __launch_bounds__(reduce_block_threads) reduce_scale_silu_split_k_rows(
    const float* const partial_sums,
    const mist::OutputColumnCount output_column_count,
    const mist::RowCount row_count,
    const SplitKCount split_k,
    const mist::ScaleSiluFactor pre_silu_scale,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t column = (blockIdx.y * reduce_block_threads) + threadIdx.x;
    if (row >= row_count.value || column >= output_column_count.value) {
        return;
    }

    const auto row_stride = static_cast<std::uint64_t>(output_column_count.value);
    const std::uint64_t split_stride = static_cast<std::uint64_t>(row_count.value) * row_stride;
    const std::uint64_t element_offset = (static_cast<std::uint64_t>(row) * row_stride) + column;

    float sum = 0.0F;
    for (std::uint32_t split_index = 0U; split_index < split_k.value; ++split_index) {
        sum = __fadd_rn(sum, partial_sums[(static_cast<std::uint64_t>(split_index) * split_stride) + element_offset]);
    }

    output_rows[element_offset] = __float2bfloat16_rn(mist::apply_bf16_scale_silu(sum, pre_silu_scale.value));
}
