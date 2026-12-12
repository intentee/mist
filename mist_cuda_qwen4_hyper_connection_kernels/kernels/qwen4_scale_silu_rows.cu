#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "activations.cuh"
#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_hyper_connection_arguments.cuh"
#include "widening.cuh"

namespace {

constexpr std::uint32_t bf16_per_uint4 = sizeof(uint4) / sizeof(__nv_bfloat16);
constexpr std::size_t words_per_uint4 = sizeof(uint4) / sizeof(std::uint32_t);

__device__ inline float apply_scale_silu(const float value, const float scale_factor)
{
    const float scaled = __fmul_rn(value, scale_factor);
    return __fmul_rn(scaled, mist::sigmoid(scaled));
}

}

extern "C" __global__ void qwen4_scale_silu_rows(
    const __nv_bfloat16* const input_rows,
    const mist::HyperScaleFactor scale_factor,
    const mist::ColumnCount column_count,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const std::uint64_t row_base = static_cast<std::uint64_t>(token) * column_count.value;

    if ((column_count.value % bf16_per_uint4) == 0U && mist::is_uint4_aligned(input_rows) &&
        mist::is_uint4_aligned(output_rows)) {
        const std::uint32_t vector_count = column_count.value / bf16_per_uint4;
        for (std::uint32_t vec = threadIdx.x; vec < vector_count; vec += blockDim.x) {
            const std::uint64_t col = static_cast<std::uint64_t>(vec) * bf16_per_uint4;
            uint4 raw {};
            std::memcpy(&raw, __builtin_assume_aligned(&input_rows[row_base + col], sizeof(uint4)), sizeof(raw));
            const std::uint32_t in_words[words_per_uint4] {raw.x, raw.y, raw.z, raw.w};
            std::uint32_t out_words[words_per_uint4] {};

#pragma unroll
            for (std::size_t idx = 0U; idx < words_per_uint4; ++idx) {
                const float even = apply_scale_silu(mist::even_bf16_of_pair(in_words[idx]), scale_factor.value);
                const float odd = apply_scale_silu(mist::odd_bf16_of_pair(in_words[idx]), scale_factor.value);
                out_words[idx] = mist::packed_bf16_pair(even, odd);
            }

            const uint4 packed {out_words[0], out_words[1], out_words[2], out_words[3]};
            std::memcpy(__builtin_assume_aligned(&output_rows[row_base + col], sizeof(uint4)), &packed, sizeof(packed));
        }
        return;
    }

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        const float activated = apply_scale_silu(mist::widened(input_rows[row_base + column]), scale_factor.value);
        output_rows[row_base + column] = __float2bfloat16_rn(activated);
    }
}
