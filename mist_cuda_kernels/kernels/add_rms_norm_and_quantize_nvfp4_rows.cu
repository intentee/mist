#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <device_types.h>
#include <vector_functions.h>

#include "add_rms_norm_row.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"
#include "reductions.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

struct Nvfp4RowQuantization {
    mist::Nvfp4InputGlobalScale input_global_scale;
    std::uint8_t* packed_code_rows;
    __nv_fp8_e4m3* block_scale_rows;
};

template <std::uint32_t ColumnsPerThread>
__device__ void add_rms_norm_and_quantize_nvfp4_row(
    const mist::AddRmsNormRowsOperands& operands,
    mist::BlockReductionScratch<float>& warp_sums,
    const Nvfp4RowQuantization& quantization)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    const std::uint32_t lane_in_nvfp4_block = threadIdx.x % mist::nvfp4_elements_per_block;
    const mist::ThreadNormalizedColumns<ColumnsPerThread> columns =
        mist::add_rms_norm_row_of_block<ColumnsPerThread>(operands, warp_sums);

#pragma unroll
    for (std::uint32_t stride = 0; stride < ColumnsPerThread; ++stride) {
        const std::uint32_t column = mist::thread_item_at_stride(stride);
        const bool holds_column = column < operands.column_count;
        const float value = holds_column ? mist::widened(columns.values[stride]) : 0.0F;
        const __nv_fp8_e4m3 block_scale =
            mist::nvfp4_block_scale(mist::nvfp4_block_absolute_maximum_of_half_warp(value), quantization.input_global_scale);
        const float scaled_value =
            __fmul_rn(value, mist::nvfp4_element_quantization_factor(block_scale, quantization.input_global_scale));
        const float next_lane_scaled_value = __shfl_down_sync(mist::full_warp_mask, scaled_value, 1);
        const std::uint64_t nvfp4_block = (row_offset + column) / mist::nvfp4_elements_per_block;

        if (holds_column && lane_in_nvfp4_block % mist::nvfp4_elements_per_packed_byte == 0) {
            quantization.packed_code_rows
                [(nvfp4_block * sizeof(mist::Nvfp4PackedBlockCodes)) + (lane_in_nvfp4_block / mist::nvfp4_elements_per_packed_byte)] =
                __nv_cvt_float2_to_fp4x2(make_float2(scaled_value, next_lane_scaled_value), __NV_E2M1, cudaRoundNearest);
        }

        if (holds_column && lane_in_nvfp4_block == 0) {
            quantization.block_scale_rows[nvfp4_block] = block_scale;
        }
    }
}

}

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
    __nv_fp8_e4m3* const block_scale_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const mist::AddRmsNormRowsOperands operands {
        residual_rows, branch_rows, norm_scale, epsilon, column_count, sum_rows, normalized_rows};
    const Nvfp4RowQuantization quantization {*input_global_scale, packed_code_rows, block_scale_rows};

    mist::dispatch_on_strides_per_thread<mist::add_rms_norm_max_columns_per_thread>(column_count, [&](const auto columns_per_thread) {
        add_rms_norm_and_quantize_nvfp4_row<decltype(columns_per_thread)::value>(operands, warp_sums, quantization);
    });
}
