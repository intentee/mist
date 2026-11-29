#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"

extern "C" __global__ void quantize_nvfp4_token_rows(
    const __nv_bfloat16* const input_rows,
    const mist::RowCount row_count,
    const mist::ColumnCount column_count,
    const mist::Nvfp4InputGlobalScale* const input_global_scale,
    std::uint8_t* const packed_code_rows,
    __nv_fp8_e4m3* const block_scale_rows)
{
    cudaGridDependencySynchronize();

    const std::uint64_t block_count =
        static_cast<std::uint64_t>(row_count.value) * (column_count.value / mist::nvfp4_elements_per_block);
    const std::uint64_t block = (static_cast<std::uint64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;

    if (block >= block_count) {
        return;
    }

    mist::quantize_nvfp4_block(
        input_rows + (block * mist::nvfp4_elements_per_block),
        *input_global_scale,
        packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
        block_scale_rows[block]);
}
