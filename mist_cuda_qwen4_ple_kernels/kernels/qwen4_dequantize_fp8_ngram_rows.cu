#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_ple_arguments.cuh"

extern "C" __global__ void qwen4_dequantize_fp8_ngram_rows(
    const __nv_fp8_storage_t* const fp8_bytes,
    const mist::PleWeightScale weight_scale,
    const mist::PleEmbedDim ple_embed_dim,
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

    const std::uint64_t row_base = static_cast<std::uint64_t>(token) * ple_embed_dim.value;

    for (std::uint32_t column = threadIdx.x; column < ple_embed_dim.value; column += blockDim.x) {
        __nv_fp8_e4m3 quantized {};
        quantized.__x = fp8_bytes[row_base + column];
        const auto dequantized = static_cast<float>(quantized);

        output_rows[row_base + column] = __float2bfloat16_rn(__fmul_rn(dequantized, weight_scale.value));
    }
}
