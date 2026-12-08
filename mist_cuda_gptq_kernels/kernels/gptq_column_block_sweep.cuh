#ifndef MIST_GPTQ_BLOCK_SWEEP_CUH
#define MIST_GPTQ_BLOCK_SWEEP_CUH

#include <cstdint>

#include "gptq_kernel_arguments.cuh"

namespace mist {

struct GptqBlockSweep {
    const float* hessian_upper_cholesky_factor;
    std::uint32_t column_count;
    std::uint32_t row_count;
    std::uint32_t block_start;
    std::uint32_t block_end;
    float* unswept_weights_and_swept_errors;
    const float* pending_updates;
    const float* group_scales;
    std::uint32_t scales_per_row;
    std::uint32_t columns_per_scale;
    const std::uint32_t* column_of_each_position;
    std::uint8_t* codes;
};

struct QuantizedGptqWeight {
    std::uint8_t code;
    float value;
};

template <typename Grid>
__device__ void sweep_gptq_column_block(const GptqBlockSweep sweep)
{
    const std::uint32_t row = (blockIdx.x * blockDim.x) + threadIdx.x;

    if (row >= sweep.row_count) {
        return;
    }

    for (std::uint32_t position = sweep.block_end; position-- > sweep.block_start;) {
        const std::uint64_t factor_row = static_cast<std::uint64_t>(position) * sweep.column_count;
        float pending_update = sweep.pending_updates[(static_cast<std::uint64_t>(position) * sweep.row_count) + row];

        for (std::uint32_t later_position = position + 1; later_position < sweep.block_end; ++later_position) {
            pending_update = __fmaf_rn(
                sweep.hessian_upper_cholesky_factor[factor_row + later_position],
                sweep.unswept_weights_and_swept_errors[(static_cast<std::uint64_t>(later_position) * sweep.row_count) + row],
                pending_update);
        }

        const std::uint64_t unswept_weight_and_swept_error_offset = (static_cast<std::uint64_t>(position) * sweep.row_count) + row;
        const float weight = sweep.unswept_weights_and_swept_errors[unswept_weight_and_swept_error_offset];
        const std::uint32_t column = sweep.column_of_each_position[position];
        const float element_scale = sweep.group_scales
            [(static_cast<std::uint64_t>(row) * sweep.scales_per_row) + (column / sweep.columns_per_scale)];
        const QuantizedGptqWeight quantized = Grid::quantized(
            __fadd_rn(weight, __fdiv_rn(pending_update, sweep.hessian_upper_cholesky_factor[factor_row + position])), element_scale);

        sweep.unswept_weights_and_swept_errors[unswept_weight_and_swept_error_offset] = __fsub_rn(weight, quantized.value);
        sweep.codes[(static_cast<std::uint64_t>(row) * sweep.column_count) + column] = quantized.code;
    }
}

}

#endif
