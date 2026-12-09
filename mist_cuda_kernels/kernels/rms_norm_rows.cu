#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "reductions.cuh"
#include "rms_norm_vectors.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

struct RmsNormRowsOperands {
    const __nv_bfloat16* input_rows;
    const float* scale;
    double epsilon;
    std::uint32_t column_count;
    __nv_bfloat16* output_rows;
};

template <std::uint32_t VectorsPerThread>
__device__ void rms_norm_row(const RmsNormRowsOperands& operands, mist::BlockReductionScratch<float>& warp_sums)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * operands.column_count;
    mist::RmsNormBf16Vector inputs[VectorsPerThread] {};
    mist::RmsNormScaleVector scales[VectorsPerThread] {};
    float sum_of_squares = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
            std::memcpy(
                &scales[stride],
                __builtin_assume_aligned(operands.scale + first_column, sizeof(uint4)),
                sizeof(mist::RmsNormScaleVector));
            std::memcpy(
                &inputs[stride],
                __builtin_assume_aligned(operands.input_rows + row_offset + first_column, sizeof(uint4)),
                sizeof(mist::RmsNormBf16Vector));

#pragma unroll
            for (const __nv_bfloat16 input : inputs[stride]) {
                const float value = mist::widened(input);

                sum_of_squares = __fmaf_rn(value, value, sum_of_squares);
            }
        }
    }

    const float inverse_root_mean_square =
        mist::inverse_root_mean_square(mist::block_sum(sum_of_squares, warp_sums), operands.column_count, operands.epsilon);

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::rms_norm_first_column_at_stride(stride);

        if (first_column < operands.column_count) {
            mist::RmsNormBf16Vector outputs;

#pragma unroll
            for (std::uint32_t element = 0; element < mist::rms_norm_columns_per_vector; ++element) {
                outputs[element] = __float2bfloat16_rn(__fmul_rn(
                    __fmul_rn(mist::widened(inputs[stride][element]), inverse_root_mean_square), scales[stride][element]));
            }

            std::memcpy(
                __builtin_assume_aligned(operands.output_rows + row_offset + first_column, sizeof(uint4)),
                &outputs,
                sizeof(mist::RmsNormBf16Vector));
        }
    }
}

}

extern "C" __global__ void rms_norm_rows(
    const __nv_bfloat16* const input_rows,
    const float* const scale,
    const double epsilon,
    const std::uint32_t column_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    mist::dispatch_on_strides_per_thread<mist::rms_norm_max_vectors_per_thread>(
        column_count / mist::rms_norm_columns_per_vector, [&](const auto vectors_per_thread) {
            rms_norm_row<decltype(vectors_per_thread)::value>(
                RmsNormRowsOperands {input_rows, scale, epsilon, column_count, output_rows}, warp_sums);
        });
}
