#include <cstdint>

#include <cuda_device_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <device_types.h>
#include <vector_functions.h>

#include "gptq_column_block_sweep.cuh"
#include "gptq_kernel_arguments.cuh"

namespace {

/// The low four bits of the pair `__nv_cvt_float2_to_fp4x2` returns, which hold the code of its first element (CUDA 13.2's `cuda_fp4.hpp` shifts the second element's code up by 4).
constexpr std::uint8_t e2m1_code_mask = 0xF;

struct Nvfp4Grid {
    __device__ static mist::QuantizedGptqWeight quantized(const float value, const float element_scale)
    {
        const auto code = static_cast<std::uint8_t>(
            __nv_cvt_float2_to_fp4x2(make_float2(__fdiv_rn(value, element_scale), 0.0F), __NV_E2M1, cudaRoundNearest)
            & e2m1_code_mask);

        return mist::QuantizedGptqWeight {
            code, __fmul_rn(__half2float(__nv_cvt_fp4_to_halfraw(code, __NV_E2M1)), element_scale)};
    }
};

}

extern "C" __global__ void sweep_gptq_column_block_to_nvfp4(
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

    mist::sweep_gptq_column_block<Nvfp4Grid>(mist::GptqBlockSweep {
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
