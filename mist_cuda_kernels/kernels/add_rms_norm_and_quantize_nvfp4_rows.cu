#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "add_rms_norm_row.cuh"
#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"
#include "reductions.cuh"

extern "C" __global__ void add_rms_norm_and_quantize_nvfp4_rows(
    const mist::ResidualRows<const __nv_bfloat16> residual_rows,
    const mist::BranchRows<const __nv_bfloat16> branch_rows,
    const float* const norm_scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::SumRows<__nv_bfloat16> sum_rows,
    const mist::NormalizedRows<__nv_bfloat16> normalized_rows,
    const mist::Nvfp4InputGlobalScale* const input_global_scale,
    std::uint8_t* const packed_code_rows,
    __nv_fp8_e4m3* const block_scale_rows)
{
    cudaGridDependencySynchronize();

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    mist::add_rms_norm_row_of_block(
        mist::AddRmsNormRowsOperands {residual_rows, branch_rows, norm_scale, epsilon, column_count, sum_rows, normalized_rows},
        warp_sums,
        [](const __nv_bfloat16) {});

    __syncthreads();

    const std::uint32_t row_block_count = column_count / mist::nvfp4_elements_per_block;
    const std::uint64_t first_row_block = static_cast<std::uint64_t>(blockIdx.x) * row_block_count;

    for (std::uint32_t row_block = threadIdx.x; row_block < row_block_count; row_block += blockDim.x) {
        const std::uint64_t block = first_row_block + row_block;

        mist::quantize_nvfp4_block(
            normalized_rows.elements + (block * mist::nvfp4_elements_per_block),
            *input_global_scale,
            packed_code_rows + (block * sizeof(mist::Nvfp4PackedBlockCodes)),
            block_scale_rows[block]);
    }
}
