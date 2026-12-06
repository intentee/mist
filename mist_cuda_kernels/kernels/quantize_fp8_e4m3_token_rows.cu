#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>
#include <vector_types.h>

#include "dependent_launch.cuh"
#include "fp8_e4m3_token_quantization.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "thread_strides.cuh"
#include "widening.cuh"

namespace {

static_assert(sizeof(uint4) == MIST_PROJECTION_TILE_VECTOR_LOAD_BYTES);

constexpr std::uint32_t max_input_vectors_per_thread = MIST_FP8_E4M3_TOKEN_QUANTIZATION_MAX_INPUT_VECTORS_PER_THREAD;
constexpr std::uint32_t bf16_elements_per_vector_load = sizeof(uint4) / sizeof(__nv_bfloat16);

using InputVector = __nv_bfloat16[bf16_elements_per_vector_load];
using CodeVector = __nv_fp8_e4m3[bf16_elements_per_vector_load];

struct TokenRowQuantization {
    const __nv_bfloat16* input_rows;
    std::uint32_t column_count;
    __nv_fp8_e4m3* code_rows;
    float* token_scales;
};

template <std::uint32_t VectorsPerThread>
__device__ void quantize_token_row(const TokenRowQuantization quantization, mist::BlockReductionScratch<float>& warp_maxima)
{
    const std::uint64_t row_offset = static_cast<std::uint64_t>(blockIdx.x) * quantization.column_count;
    InputVector input_vectors[VectorsPerThread] {};
    float absolute_maximum = 0.0F;

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::thread_item_at_stride(stride) * bf16_elements_per_vector_load;

        if (first_column < quantization.column_count) {
            std::memcpy(
                &input_vectors[stride],
                __builtin_assume_aligned(quantization.input_rows + row_offset + first_column, sizeof(uint4)),
                sizeof(InputVector));
        }
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
#pragma unroll
        for (const __nv_bfloat16 value : input_vectors[stride]) {
            absolute_maximum = fmaxf(absolute_maximum, fabsf(mist::widened(value)));
        }
    }

    const float token_scale = mist::fp8_e4m3_token_scale(mist::block_maximum(absolute_maximum, warp_maxima));

    if (threadIdx.x == 0) {
        quantization.token_scales[blockIdx.x] = token_scale;
    }

#pragma unroll
    for (std::uint32_t stride = 0; stride < VectorsPerThread; ++stride) {
        const std::uint32_t first_column = mist::thread_item_at_stride(stride) * bf16_elements_per_vector_load;

        if (first_column < quantization.column_count) {
            CodeVector codes;

#pragma unroll
            for (std::uint32_t element = 0; element < bf16_elements_per_vector_load; ++element) {
                codes[element] = mist::fp8_e4m3_token_code(mist::widened(input_vectors[stride][element]), token_scale);
            }

            std::memcpy(
                __builtin_assume_aligned(quantization.code_rows + row_offset + first_column, sizeof(CodeVector)),
                &codes,
                sizeof(CodeVector));
        }
    }
}

}

extern "C" __global__ void quantize_fp8_e4m3_token_rows(
    const __nv_bfloat16* const input_rows,
    const mist::ColumnCount column_count,
    __nv_fp8_e4m3* const code_rows,
    float* const token_scales,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_maxima;

    mist::dispatch_on_strides_per_thread<max_input_vectors_per_thread>(
        column_count.value / bf16_elements_per_vector_load, [&](const auto vectors_per_thread) {
            quantize_token_row<decltype(vectors_per_thread)::value>(
                TokenRowQuantization {input_rows, column_count.value, code_rows, token_scales}, warp_maxima);
        });
}
