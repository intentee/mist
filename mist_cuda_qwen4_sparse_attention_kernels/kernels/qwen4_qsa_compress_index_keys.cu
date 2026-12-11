#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace {

struct GroupCompressionConfig {
    std::uint32_t index_head_dim;
    std::uint32_t rotary_dim;
    std::uint32_t compress_ratio;
    std::uint32_t groups_per_page;
    std::uint32_t page_table_offset;
    double epsilon;
    const __nv_bfloat16* k_norm_weight;
    const float* rotary_inv_freq;
    const std::uint32_t* page_tables;
    __nv_bfloat16* compressed_key_pages;
};

__device__ inline void emit_compressed_group(
    const GroupCompressionConfig& config,
    const __nv_bfloat16 (&tail_values)[mist::qsa_max_compress_ratio],
    const std::uint32_t group_index,
    mist::BlockReductionScratch<float>& warp_sums,
    float (&group_key)[mist::qsa_max_index_head_dim])
{
    const std::uint32_t col = threadIdx.x;
    const auto group_divisor = static_cast<float>(config.compress_ratio);
    float sum_of_squares = 0.0F;

    if (col < config.index_head_dim) {
        float mean_sum = 0.0F;
        for (std::uint32_t idx = 0U; idx < config.compress_ratio; ++idx) {
            mean_sum = __fadd_rn(mean_sum, mist::widened(tail_values[idx]));
        }
        const float mean_bf16 = mist::widened(__float2bfloat16_rn(__fdiv_rn(mean_sum, group_divisor)));
        group_key[col] = mean_bf16;
        sum_of_squares = __fmul_rn(mean_bf16, mean_bf16);
    }

    const float inverse_rms = mist::inverse_root_mean_square(
        mist::block_sum(sum_of_squares, warp_sums), config.index_head_dim, config.epsilon);

    if (col < config.index_head_dim) {
        const float weight =
            __fadd_rn(mist::qsa_unit_weight_offset, mist::widened(config.k_norm_weight[col]));
        group_key[col] =
            mist::widened(__float2bfloat16_rn(__fmul_rn(__fmul_rn(group_key[col], inverse_rms), weight)));
    }
    __syncthreads();

    const std::uint32_t group_start_position = group_index * config.compress_ratio;
    mist::apply_partial_rope_in_shared(
        group_key,
        config.rotary_inv_freq,
        mist::PartialRopePosition {group_start_position, config.rotary_dim, col});
    __syncthreads();

    if (col < config.index_head_dim) {
        const std::uint32_t physical_page =
            config.page_tables[config.page_table_offset + (group_index / config.groups_per_page)];
        const std::uint32_t group_in_page = group_index % config.groups_per_page;
        const std::uint64_t page_offset =
            ((static_cast<std::uint64_t>(physical_page) * config.groups_per_page) + group_in_page) *
            config.index_head_dim;
        config.compressed_key_pages[page_offset + col] = __float2bfloat16_rn(group_key[col]);
    }
    __syncthreads();
}

}

extern "C" __global__ void qwen4_qsa_compress_index_keys(
    const mist::QsaIndexQkRows<const __nv_bfloat16> index_qk_rows,
    const mist::KeyNormScale<const __nv_bfloat16> k_norm_weight,
    const mist::RotaryInverseFrequencies<const float> rotary_inv_freq,
    const mist::Epsilon epsilon,
    const mist::QsaCompressionTailStates<__nv_bfloat16> compression_tail_states,
    const mist::QsaCompressedKeyPages<__nv_bfloat16> compressed_key_pages,
    const mist::QsaPageTables<const std::uint32_t> page_tables,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::QsaSequencePageTableOffsets<const std::uint32_t> sequence_page_table_offsets,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::QsaSequencePastLengths<const std::uint32_t> sequence_past_lengths,
    const mist::QsaIndexHeadCount index_n_heads,
    const mist::QsaIndexHeadDim index_head_dim,
    const mist::QsaRotaryDim rotary_dim,
    const mist::QsaCompressRatio compress_ratio,
    const mist::QsaGroupsPerPage groups_per_page,
    const mist::SequenceCount sequence_count,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ float group_key[mist::qsa_max_index_head_dim];

    const std::uint32_t sequence = blockIdx.x;
    const std::uint32_t col = threadIdx.x;

    if (sequence >= sequence_count.value || index_head_dim.value == 0U ||
        index_head_dim.value > mist::qsa_max_index_head_dim || compress_ratio.value < 2U ||
        compress_ratio.value > mist::qsa_max_compress_ratio || groups_per_page.value == 0U ||
        rotary_dim.value > index_head_dim.value) {
        return;
    }

    const std::uint32_t token_count = sequence_token_counts.elements[sequence];

    if (token_count == 0U) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[sequence];
    const std::uint32_t token_start = sequence_token_starts.elements[sequence];
    const std::uint32_t past_length = sequence_past_lengths.elements[sequence];
    const std::uint32_t max_tail = compress_ratio.value - 1U;
    const std::uint64_t qk_stride = static_cast<std::uint64_t>(index_n_heads.value + 1U) * index_head_dim.value;
    const std::uint64_t k_column_offset = static_cast<std::uint64_t>(index_n_heads.value) * index_head_dim.value;
    const std::uint64_t tail_slot_base = static_cast<std::uint64_t>(slot) * max_tail * index_head_dim.value;
    const GroupCompressionConfig config {
        index_head_dim.value,
        rotary_dim.value,
        compress_ratio.value,
        groups_per_page.value,
        sequence_page_table_offsets.elements[sequence],
        epsilon.value,
        k_norm_weight.elements,
        rotary_inv_freq.elements,
        page_tables.elements,
        compressed_key_pages.elements,
    };

    __nv_bfloat16 tail_values[mist::qsa_max_compress_ratio] {};
    std::uint32_t tail_length = past_length % compress_ratio.value;

    if (col < index_head_dim.value) {
        for (std::uint32_t idx = 0U; idx < tail_length; ++idx) {
            tail_values[idx] =
                compression_tail_states.elements[tail_slot_base + (static_cast<std::uint64_t>(idx) * index_head_dim.value) + col];
        }
    }

    for (std::uint32_t step = 0U; step < token_count; ++step) {
        const std::uint32_t position = past_length + step;
        const std::uint64_t token_base =
            (static_cast<std::uint64_t>(token_start + step) * qk_stride) + k_column_offset;

        if (col < index_head_dim.value) {
            tail_values[tail_length] = index_qk_rows.elements[token_base + col];
        }
        ++tail_length;

        if (tail_length == compress_ratio.value) {
            emit_compressed_group(config, tail_values, position / compress_ratio.value, warp_sums, group_key);
            tail_length = 0U;
        }
    }

    if (col < index_head_dim.value) {
        for (std::uint32_t idx = 0U; idx < max_tail; ++idx) {
            compression_tail_states.elements[tail_slot_base + (static_cast<std::uint64_t>(idx) * index_head_dim.value) + col] =
                idx < tail_length ? tail_values[idx] : __float2bfloat16_rn(0.0F);
        }
    }
}
