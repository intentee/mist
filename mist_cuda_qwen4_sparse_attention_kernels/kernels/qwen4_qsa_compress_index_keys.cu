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
    std::uint32_t page_stride_elements;
    std::uint32_t page_table_offset;
    std::uint32_t kv_position_offset;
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

    const std::uint32_t raw_group_start = group_index * config.compress_ratio;
    const std::uint32_t group_start_position =
        raw_group_start > config.kv_position_offset ? raw_group_start - config.kv_position_offset : 0U;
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
            (static_cast<std::uint64_t>(physical_page) * config.page_stride_elements) +
            (static_cast<std::uint64_t>(group_in_page) * config.index_head_dim);
        config.compressed_key_pages[page_offset + col] = __float2bfloat16_rn(group_key[col]);
    }
    __syncthreads();
}

struct SequenceCompressionContext {
    std::uint32_t token_start;
    std::uint32_t token_count;
    std::uint32_t past_length;
    std::uint32_t first_group;
    std::uint32_t completed_groups;
    std::uint32_t tail_length_before;
    std::uint32_t tail_length_after;
    std::uint32_t max_tail;
    std::uint64_t qk_stride;
    std::uint64_t k_column_offset;
    std::uint64_t tail_slot_base;
    bool defer_tail_update;
    const __nv_bfloat16* index_qk_rows;
    __nv_bfloat16* compression_tail_states;
};

struct KeyColumnCoords {
    std::uint32_t step;
    std::uint32_t col;
};

__device__ inline __nv_bfloat16 load_sequence_key_column(
    const SequenceCompressionContext& seq,
    const KeyColumnCoords coords)
{
    const std::uint64_t token_base =
        (static_cast<std::uint64_t>(seq.token_start + coords.step) * seq.qk_stride) + seq.k_column_offset;
    return seq.index_qk_rows[token_base + coords.col];
}

__device__ inline void write_updated_tail_state(
    const GroupCompressionConfig& config,
    const SequenceCompressionContext& seq,
    const __nv_bfloat16 (&old_tail)[mist::qsa_max_compress_ratio])
{
    const std::uint32_t col = threadIdx.x;

    if (col >= config.index_head_dim) {
        return;
    }

    const std::uint32_t new_tail_start_step = seq.token_count - seq.tail_length_after;

    for (std::uint32_t idx = 0U; idx < seq.max_tail; ++idx) {
        __nv_bfloat16 value = __float2bfloat16_rn(0.0F);

        if (idx < seq.tail_length_after) {
            if (seq.completed_groups == 0U) {
                value = idx < seq.tail_length_before
                    ? old_tail[idx]
                    : load_sequence_key_column(seq, KeyColumnCoords {idx - seq.tail_length_before, col});
            } else {
                value = load_sequence_key_column(seq, KeyColumnCoords {new_tail_start_step + idx, col});
            }
        }
        seq.compression_tail_states
            [seq.tail_slot_base + (static_cast<std::uint64_t>(idx) * config.index_head_dim) + col] = value;
    }
}

__device__ inline void compress_first_group_and_update_tail(
    const GroupCompressionConfig& config,
    const SequenceCompressionContext& seq,
    mist::BlockReductionScratch<float>& warp_sums,
    float (&group_key)[mist::qsa_max_index_head_dim])
{
    const std::uint32_t col = threadIdx.x;
    __nv_bfloat16 old_tail[mist::qsa_max_compress_ratio] {};

    if (col < config.index_head_dim) {
        for (std::uint32_t idx = 0U; idx < seq.tail_length_before; ++idx) {
            old_tail[idx] = seq.compression_tail_states
                                [seq.tail_slot_base + (static_cast<std::uint64_t>(idx) * config.index_head_dim) + col];
        }
    }

    if (seq.completed_groups > 0U) {
        __nv_bfloat16 first_group_values[mist::qsa_max_compress_ratio] {};

        if (col < config.index_head_dim) {
            for (std::uint32_t idx = 0U; idx < config.compress_ratio; ++idx) {
                first_group_values[idx] = idx < seq.tail_length_before
                    ? old_tail[idx]
                    : load_sequence_key_column(seq, KeyColumnCoords {idx - seq.tail_length_before, col});
            }
        }
        emit_compressed_group(config, first_group_values, seq.first_group, warp_sums, group_key);
    }

    if (!seq.defer_tail_update) {
        write_updated_tail_state(config, seq, old_tail);
    }
}

__device__ inline void compress_independent_groups(
    const GroupCompressionConfig& config,
    const SequenceCompressionContext& seq,
    const std::uint32_t first_local_group,
    mist::BlockReductionScratch<float>& warp_sums,
    float (&group_key)[mist::qsa_max_index_head_dim])
{
    const std::uint32_t col = threadIdx.x;

    for (std::uint32_t local_group = first_local_group; local_group < seq.completed_groups; local_group += gridDim.y) {
        const std::uint32_t group_index = seq.first_group + local_group;
        const std::uint32_t first_step = (group_index * config.compress_ratio) - seq.past_length;
        __nv_bfloat16 group_values[mist::qsa_max_compress_ratio] {};

        if (col < config.index_head_dim) {
            for (std::uint32_t idx = 0U; idx < config.compress_ratio; ++idx) {
                group_values[idx] = load_sequence_key_column(seq, KeyColumnCoords {first_step + idx, col});
            }
        }
        emit_compressed_group(config, group_values, group_index, warp_sums, group_key);
    }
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
    const mist::QsaPageStrideElements compressed_key_page_stride_elements,
    const mist::SequenceCount sequence_count,
    const mist::QsaDeferTailUpdate defer_tail_update,
    const mist::QsaKvPositionOffset kv_position_offset,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ float group_key[mist::qsa_max_index_head_dim];

    const std::uint32_t sequence = blockIdx.x;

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
    const std::uint32_t past_length = sequence_past_lengths.elements[sequence] + kv_position_offset.value;
    const std::uint32_t total_positions = past_length + token_count;
    const std::uint32_t first_group = past_length / compress_ratio.value;
    const std::uint32_t completed_groups = (total_positions / compress_ratio.value) - first_group;
    const std::uint32_t max_tail = compress_ratio.value - 1U;
    const GroupCompressionConfig config {
        index_head_dim.value,
        rotary_dim.value,
        compress_ratio.value,
        groups_per_page.value,
        compressed_key_page_stride_elements.value,
        sequence_page_table_offsets.elements[sequence],
        kv_position_offset.value,
        epsilon.value,
        k_norm_weight.elements,
        rotary_inv_freq.elements,
        page_tables.elements,
        compressed_key_pages.elements,
    };
    const SequenceCompressionContext seq {
        sequence_token_starts.elements[sequence],
        token_count,
        past_length,
        first_group,
        completed_groups,
        past_length % compress_ratio.value,
        total_positions % compress_ratio.value,
        max_tail,
        static_cast<std::uint64_t>(index_n_heads.value + 1U) * index_head_dim.value,
        static_cast<std::uint64_t>(index_n_heads.value) * index_head_dim.value,
        static_cast<std::uint64_t>(slot) * max_tail * index_head_dim.value,
        defer_tail_update.value != 0U,
        index_qk_rows.elements,
        compression_tail_states.elements,
    };

    if (blockIdx.y == 0U) {
        compress_first_group_and_update_tail(config, seq, warp_sums, group_key);
        compress_independent_groups(config, seq, gridDim.y, warp_sums, group_key);
    } else {
        compress_independent_groups(config, seq, blockIdx.y, warp_sums, group_key);
    }
}
