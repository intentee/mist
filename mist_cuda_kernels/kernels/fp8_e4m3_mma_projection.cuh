#ifndef MIST_FP8_E4M3_MMA_PROJECTION_CUH
#define MIST_FP8_E4M3_MMA_PROJECTION_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "mma_projection_tile.cuh"

namespace mist {

template <typename Shape>
__device__ inline void project_fp8_e4m3_rows_on_tensor_cores(
    const __nv_fp8_e4m3* const input_code_rows,
    const TokenScales<const float> token_scales,
    const WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const OutputChannelScales<const float> output_channel_scales,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    __nv_bfloat16* const output_rows,
    typename Shape::Staging& staging)
{
    project_mma_tile<Shape>(
        input_code_rows,
        WeightRows<const __nv_fp8_e4m3> {weight_code_rows.elements},
        input_column_count,
        output_column_count,
        row_count,
        staging,
        [&](const ProjectionOutputElement element, const float sum) {
            output_rows[element.projection_output_offset] = __float2bfloat16_rn(__fmul_rn(
                token_scales.elements[element.projection_output_offset / output_column_count.value],
                __fmul_rn(output_channel_scales.elements[element.output_column], sum)));
        });
}

}

#endif
