#ifndef MIST_ADD_RMS_NORM_ROW_CUH
#define MIST_ADD_RMS_NORM_ROW_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace mist {

struct AddRmsNormRowsOperands {
    ResidualRows<const __nv_bfloat16> residual_rows;
    BranchRows<const __nv_bfloat16> branch_rows;
    const float* norm_scale;
    double epsilon;
    std::uint32_t column_count;
    SumRows<__nv_bfloat16> sum_rows;
    NormalizedRows<__nv_bfloat16> normalized_rows;
};

template <typename NormalizedElementVisitor>
__device__ inline void add_rms_norm_row_of_block(
    const AddRmsNormRowsOperands& operands,
    BlockReductionScratch<float>& warp_sums,
    const NormalizedElementVisitor visit_normalized_element)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    float sum_of_squares = 0.0F;

    for (std::uint32_t column = threadIdx.x; column < operands.column_count; column += blockDim.x) {
        const __nv_bfloat16 sum = __double2bfloat16(__dadd_rn(
            static_cast<double>(__bfloat162float(operands.residual_rows.elements[row_offset + column])),
            static_cast<double>(__bfloat162float(operands.branch_rows.elements[row_offset + column]))));
        const float value = __bfloat162float(sum);

        operands.sum_rows.elements[row_offset + column] = sum;
        sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
    }

    const float row_sum_of_squares = block_sum(sum_of_squares, warp_sums);
    const float inverse_root_mean_square = __fdiv_rn(
        1.0F,
        __fsqrt_rn(__fadd_rn(
            __fdiv_rn(row_sum_of_squares, static_cast<float>(operands.column_count)),
            __double2float_rn(operands.epsilon))));

    for (std::uint32_t column = threadIdx.x; column < operands.column_count; column += blockDim.x) {
        const float value = __bfloat162float(operands.sum_rows.elements[row_offset + column]);
        const __nv_bfloat16 normalized =
            __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inverse_root_mean_square), operands.norm_scale[column]));

        operands.normalized_rows.elements[row_offset + column] = normalized;
        visit_normalized_element(normalized);
    }
}

}

#endif
