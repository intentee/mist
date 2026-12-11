#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

extern "C" __global__ void qwen4_qsa_prepare_index_queries(
    const mist::QsaIndexQkRows<const __nv_bfloat16> index_qk_rows,
    const mist::QueryNormScale<const __nv_bfloat16> q_norm_weight,
    const mist::RotaryInverseFrequencies<const float> rotary_inv_freq,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::Epsilon epsilon,
    const mist::QsaIndexHeadCount index_n_heads,
    const mist::QsaIndexHeadDim index_head_dim,
    const mist::QsaRotaryDim rotary_dim,
    const mist::TokenCount token_count,
    const mist::QsaIndexedQueries<__nv_bfloat16> indexed_queries,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ float head_values[mist::qsa_max_index_head_dim];

    if (index_head_dim.value == 0U || index_head_dim.value > mist::qsa_max_index_head_dim ||
        rotary_dim.value > index_head_dim.value) {
        return;
    }

    const std::uint64_t total_heads = static_cast<std::uint64_t>(token_count.value) * index_n_heads.value;
    const std::uint64_t linear_head = blockIdx.x;

    if (linear_head >= total_heads) {
        return;
    }

    const std::uint64_t token = linear_head / index_n_heads.value;
    const std::uint64_t head = linear_head % index_n_heads.value;
    const std::uint64_t qk_stride = static_cast<std::uint64_t>(index_n_heads.value + 1U) * index_head_dim.value;
    const std::uint64_t input_base = (token * qk_stride) + (head * index_head_dim.value);
    const std::uint64_t output_base = linear_head * index_head_dim.value;
    const std::uint32_t col = threadIdx.x;

    float sum_of_squares = 0.0F;
    if (col < index_head_dim.value) {
        const float value = mist::widened(index_qk_rows.elements[input_base + col]);
        head_values[col] = value;
        sum_of_squares = __fmul_rn(value, value);
    }

    const float inverse_rms = mist::inverse_root_mean_square(
        mist::block_sum(sum_of_squares, warp_sums), index_head_dim.value, epsilon.value);

    if (col < index_head_dim.value) {
        const float weight = __fadd_rn(mist::qsa_unit_weight_offset, mist::widened(q_norm_weight.elements[col]));
        head_values[col] =
            mist::widened(__float2bfloat16_rn(__fmul_rn(__fmul_rn(head_values[col], inverse_rms), weight)));
    }
    __syncthreads();

    mist::apply_partial_rope_in_shared(
        head_values,
        rotary_inv_freq.elements,
        mist::PartialRopePosition {token_positions.elements[token], rotary_dim.value, col});
    __syncthreads();

    if (col < index_head_dim.value) {
        indexed_queries.elements[output_base + col] = __float2bfloat16_rn(head_values[col]);
    }
}
