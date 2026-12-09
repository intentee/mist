#include <cmath>
#include <cstdint>
#include <cstring>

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
#include "rms_norm_vectors.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

struct Nvfp4RowQuantization {
    mist::Nvfp4InputGlobalScale input_global_scale;
    std::uint8_t* packed_code_rows;
    __nv_fp8_e4m3* block_scale_rows;
};

template <std::uint32_t VectorsPerThread>
__device__ void add_rms_norm_and_quantize_nvfp4_row(
    const mist::AddRmsNormRowsOperands& operands,
    mist::BlockReductionScratch<float>& warp_sums,
    const Nvfp4RowQuantization& quantization)
{
    using PackedCodesOfVector = std::uint8_t[mist::rms_norm_columns_per_vector / mist::nvfp4_elements_per_packed_byte];

    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    const mist::ThreadNormalizedVectors<VectorsPerThread> vectors =
        mist::add_rms_norm_row_of_block<VectorsPerThread>(operands, warp_sums);

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::rms_norm_first_column_at_stride(stride);
        const bool holds_vector = first_column < operands.column_count;
        float vector_absolute_maximum = 0.0F;

        if (holds_vector) {
#pragma unroll
            for (const __nv_bfloat16 value : vectors.values[stride]) {
                vector_absolute_maximum = fmaxf(vector_absolute_maximum, fabsf(mist::widened(value)));
            }
        }

        const __nv_fp8_e4m3 block_scale = mist::nvfp4_block_scale(
            fmaxf(vector_absolute_maximum, __shfl_xor_sync(mist::full_warp_mask, vector_absolute_maximum, 1)),
            quantization.input_global_scale);
        const float element_quantization_factor =
            mist::nvfp4_element_quantization_factor(block_scale, quantization.input_global_scale);

        if (holds_vector) {
            const std::uint64_t first_element = row_offset + first_column;
            PackedCodesOfVector packed_codes;

#pragma unroll
            for (std::uint32_t pair = 0; pair < sizeof(PackedCodesOfVector); ++pair) {
                packed_codes[pair] = __nv_cvt_float2_to_fp4x2(
                    make_float2(
                        __fmul_rn(mist::widened(vectors.values[stride][2 * pair]), element_quantization_factor),
                        __fmul_rn(mist::widened(vectors.values[stride][(2 * pair) + 1]), element_quantization_factor)),
                    __NV_E2M1,
                    cudaRoundNearest);
            }

            std::memcpy(
                __builtin_assume_aligned(
                    quantization.packed_code_rows + (first_element / mist::nvfp4_elements_per_packed_byte), sizeof(PackedCodesOfVector)),
                &packed_codes,
                sizeof(PackedCodesOfVector));

            if (first_element % mist::nvfp4_elements_per_block == 0) {
                quantization.block_scale_rows[first_element / mist::nvfp4_elements_per_block] = block_scale;
            }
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

    mist::dispatch_on_strides_per_thread<mist::rms_norm_max_vectors_per_thread>(
        column_count / mist::rms_norm_columns_per_vector, [&](const auto vectors_per_thread) {
            add_rms_norm_and_quantize_nvfp4_row<decltype(vectors_per_thread)::value>(operands, warp_sums, quantization);
        });
}
