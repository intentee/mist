#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t max_staged_rotated_pairs = MIST_ATTENTION_MAX_HEAD_DIMENSION / 2;
constexpr std::uint32_t max_block_threads = MIST_MAX_THREADS_PER_BLOCK;

struct AttentionHeadRow {
    const __nv_bfloat16* input;
    __nv_bfloat16* output;
    const float* norm_scale;
    double norm_epsilon;
};

struct TokenHead {
    std::uint32_t token;
    std::uint32_t query_then_key_head;
};

struct AttentionHeadArrays {
    mist::Queries<const __nv_bfloat16> queries;
    mist::Keys<const __nv_bfloat16> keys;
    mist::QueryNormScale<const float> query_norm_scale;
    mist::KeyNormScale<const float> key_norm_scale;
    mist::QueryNormEpsilon query_norm_epsilon;
    mist::KeyNormEpsilon key_norm_epsilon;
    mist::QueryHeadCount query_head_count;
    mist::KeyValueHeadCount key_value_head_count;
    mist::HeadColumnCount head_column_count;
    mist::NormalizedAndRotatedQueries<__nv_bfloat16> normalized_and_rotated_queries;
    mist::NormalizedAndRotatedKeys<__nv_bfloat16> normalized_and_rotated_keys;
};

__device__ AttentionHeadRow attention_head_row(const AttentionHeadArrays& heads, const TokenHead token_head)
{
    if (token_head.query_then_key_head < heads.query_head_count.value) {
        const std::uint64_t first_element =
            ((static_cast<std::uint64_t>(token_head.token) * heads.query_head_count.value) + token_head.query_then_key_head) * heads.head_column_count.value;

        return AttentionHeadRow {
            &heads.queries.elements[first_element],
            &heads.normalized_and_rotated_queries.elements[first_element],
            heads.query_norm_scale.elements,
            heads.query_norm_epsilon.value,
        };
    }

    const std::uint64_t first_element =
        ((static_cast<std::uint64_t>(token_head.token) * heads.key_value_head_count.value) + (token_head.query_then_key_head - heads.query_head_count.value)) *
        heads.head_column_count.value;

    return AttentionHeadRow {
        &heads.keys.elements[first_element],
        &heads.normalized_and_rotated_keys.elements[first_element],
        heads.key_norm_scale.elements,
        heads.key_norm_epsilon.value,
    };
}

}

extern "C" __global__ void normalize_and_rotate_attention_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::Keys<const __nv_bfloat16> keys,
    const mist::QueryNormScale<const float> query_norm_scale,
    const mist::KeyNormScale<const float> key_norm_scale,
    const mist::QueryNormEpsilon query_norm_epsilon,
    const mist::KeyNormEpsilon key_norm_epsilon,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::RotaryInverseFrequencies<const double> inverse_frequencies,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount key_value_head_count,
    const mist::HeadColumnCount head_column_count,
    const mist::RotatedPairCount rotated_pair_count,
    const mist::NormalizedAndRotatedQueries<__nv_bfloat16> normalized_and_rotated_queries,
    const mist::NormalizedAndRotatedKeys<__nv_bfloat16> normalized_and_rotated_keys)
{
    __shared__ double rotary_cosines[max_staged_rotated_pairs];
    __shared__ double rotary_sines[max_staged_rotated_pairs];
    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ __nv_bfloat16 normalized_elements[max_block_threads];

    cudaGridDependencySynchronize();

    const AttentionHeadRow row = attention_head_row(
        AttentionHeadArrays {
            queries,
            keys,
            query_norm_scale,
            key_norm_scale,
            query_norm_epsilon,
            key_norm_epsilon,
            query_head_count,
            key_value_head_count,
            head_column_count,
            normalized_and_rotated_queries,
            normalized_and_rotated_keys,
        },
        TokenHead {blockIdx.x, blockIdx.y});
    const std::uint32_t column = threadIdx.x;
    const bool holds_column = column < head_column_count.value;

    if (column < rotated_pair_count.value) {
        sincos(
            __dmul_rn(static_cast<double>(token_positions.elements[blockIdx.x]), inverse_frequencies.elements[column]),
            &rotary_sines[column],
            &rotary_cosines[column]);
    }

    const float value = holds_column ? __bfloat162float(row.input[column]) : 0.0F;
    const float inverse_root_mean_square = mist::inverse_root_mean_square(
        mist::block_sum(__fmaf_rn(value, value, 0.0F), warp_sums), head_column_count.value, row.norm_epsilon);
    const __nv_bfloat16 normalized =
        __float2bfloat16_rn(__fmul_rn(__fmul_rn(value, inverse_root_mean_square), holds_column ? row.norm_scale[column] : 0.0F));

    normalized_elements[column] = normalized;

    __syncthreads();

    if (holds_column && column < rotated_pair_count.value) {
        const auto first = static_cast<double>(__bfloat162float(normalized));
        const auto second = static_cast<double>(__bfloat162float(normalized_elements[column + rotated_pair_count.value]));

        row.output[column] =
            __double2bfloat16(__dsub_rn(__dmul_rn(first, rotary_cosines[column]), __dmul_rn(second, rotary_sines[column])));
        row.output[column + rotated_pair_count.value] =
            __double2bfloat16(__dadd_rn(__dmul_rn(second, rotary_cosines[column]), __dmul_rn(first, rotary_sines[column])));
    } else if (holds_column && column >= 2 * rotated_pair_count.value) {
        row.output[column] = normalized;
    }
}
