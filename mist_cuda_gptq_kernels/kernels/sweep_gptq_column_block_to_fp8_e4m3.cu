#include <cstdint>

#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "gptq_column_block_sweep.cuh"
#include "gptq_kernel_arguments.cuh"

namespace {

struct Fp8E4m3Grid {
    __device__ static mist::QuantizedGptqWeight quantized(const float value, const float element_scale)
    {
        const __nv_fp8_e4m3 code = __nv_fp8_e4m3(__fdiv_rn(value, element_scale));

        return mist::QuantizedGptqWeight {code.__x, __fmul_rn(static_cast<float>(code), element_scale)};
    }
};

}

extern "C" __global__ void sweep_gptq_column_block_to_fp8_e4m3(
    const float* const hessian_upper_cholesky_factor,
    const mist::ColumnCount column_count,
    const mist::RowCount row_count,
    const mist::BlockStart block_start,
    const mist::BlockEnd block_end,
    float* const unswept_weights_and_swept_errors,
    const float* const pending_updates,
    const float* const group_scales,
    const mist::ScalesPerRow scales_per_row,
    const mist::ColumnsPerScale columns_per_scale,
    const std::uint32_t* const column_of_each_position,
    std::uint8_t* const codes)
{
    cudaGridDependencySynchronize();

    mist::sweep_gptq_column_block<Fp8E4m3Grid>(mist::GptqBlockSweep {
        hessian_upper_cholesky_factor,
        column_count.value,
        row_count.value,
        block_start.value,
        block_end.value,
        unswept_weights_and_swept_errors,
        pending_updates,
        group_scales,
        scales_per_row.value,
        columns_per_scale.value,
        column_of_each_position,
        codes});
}
