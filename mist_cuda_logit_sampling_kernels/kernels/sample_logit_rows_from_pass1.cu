#include <cstdint>
#include <cstring>

#include <cuda_device_runtime_api.h>

#include "reductions.cuh"
#include "sample_logit_rows_common.cuh"

namespace {

constexpr std::uint32_t max_splits_per_merge_batch =
    mist::logit_sampling::smem_sort_capacity / mist::logit_sampling::fast_top_k_capacity;

struct SplitMergeRange {
    std::uint32_t row_index;
    std::uint32_t split_count;
    std::uint32_t first_split;
    std::uint32_t batch_split_count;
};

__device__ inline void load_split_top_k_batch(
    const mist::logit_sampling::ConstPass1PartialsPtr pass1_partials,
    const SplitMergeRange range,
    mist::logit_sampling::SharedScratch& scratch)
{
    using namespace mist::logit_sampling;

    const std::uint32_t total_slots = smem_sort_capacity;
    for (std::uint32_t idx = threadIdx.x; idx < total_slots; idx += sampling_block_threads) {
        const std::uint32_t local_split = idx / fast_top_k_capacity;
        const std::uint32_t rank = idx % fast_top_k_capacity;
        Candidate loaded {0.0F, invalid_token_id};
        if (local_split < range.batch_split_count) {
            const std::uint32_t split_idx = range.first_split + local_split;
            const std::uint32_t* const partial = pass1_partials.elements +
                (((static_cast<std::uint64_t>(range.row_index) * range.split_count) + split_idx) *
                 pass1_partial_word_count);
            const std::uint32_t base = pass1_header_word_count + (rank * words_per_candidate);
            loaded = Candidate {__uint_as_float(partial[base]), partial[base + 1U]};
        }
        scratch.candidates[idx] = loaded;
    }
    __syncthreads();
}

}

extern "C" __global__ void __launch_bounds__(mist::logit_sampling::sampling_block_threads)
    sample_logit_rows_from_pass1(
        const float* const logit_rows,
        const mist::logit_sampling::VocabularyTokenBitsPtr vocabulary_token_bits,
        const mist::logit_sampling::RowAllowedBitmasksPtr row_allowed_bitmasks,
        const mist::logit_sampling::RowDisallowedTokenIdsPtr row_disallowed_token_ids,
        const mist::logit_sampling::RowConfigWordsPtr row_config_words,
        const mist::logit_sampling::ConstPass1PartialsPtr pass1_partials,
        const mist::logit_sampling::Pass1SplitCount split_count,
        const std::uint32_t logit_row_width,
        std::uint32_t* const sampled_records)
{
    using namespace mist::logit_sampling;

    cudaGridDependencySynchronize();

    __shared__ SharedScratch scratch;

    const std::uint32_t row_index = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    RowSamplingConfig config {};
    std::memcpy(
        &config,
        row_config_words.elements + (static_cast<std::uint64_t>(row_index) * config_word_count),
        sizeof(config));

    if (tid < mist::threads_per_warp) {
        Pass1Accumulator acc = empty_pass1();
        if (tid < split_count.value) {
            const std::uint32_t* const partial = pass1_partials.elements +
                (((static_cast<std::uint64_t>(row_index) * split_count.value) + tid) * pass1_partial_word_count);
            acc = Pass1Accumulator {
                partial[0],
                partial[1],
                partial[2],
                Candidate {__uint_as_float(partial[3]), partial[4]},
            };
        }
        acc = warp_reduce_pass1(acc);
        if (tid == 0U) {
            scratch.warp_pass1[0] = acc;
        }
    }
    __syncthreads();

    const Pass1Accumulator pass1 = scratch.warp_pass1[0];
    const bool is_greedy = (config.flags & flag_is_greedy) != 0U;
    const std::uint32_t eff_k = min(config.top_k, pass1.allowed_count);
    const bool use_precomputed_top_k =
        pass1.has_non_finite == 0U && pass1.allowed_count > 0U && eff_k > 1U && should_collect_fast_top_k(config);

    if (use_precomputed_top_k) {
        const std::uint32_t first_batch = min(split_count.value, max_splits_per_merge_batch);
        load_split_top_k_batch(
            pass1_partials, SplitMergeRange {row_index, split_count.value, 0U, first_batch}, scratch);
        bitonic_sort_candidates(scratch.candidates, smem_sort_capacity);

        if (split_count.value > max_splits_per_merge_batch) {
            Candidate first_half_top {0.0F, invalid_token_id};
            if (tid < fast_top_k_capacity) {
                first_half_top = scratch.candidates[tid];
            }
            __syncthreads();

            const std::uint32_t second_batch = split_count.value - max_splits_per_merge_batch;
            load_split_top_k_batch(
                pass1_partials,
                SplitMergeRange {row_index, split_count.value, max_splits_per_merge_batch, second_batch},
                scratch);
            bitonic_sort_candidates(scratch.candidates, smem_sort_capacity);

            if (tid < fast_top_k_capacity) {
                scratch.candidates[fast_top_k_capacity + tid] = first_half_top;
            }
            __syncthreads();
            bitonic_sort_candidates(scratch.candidates, two_half_merge_count);
        }
    }

    const bool needs_disallowed_cache =
        pass1.has_non_finite == 0U && pass1.allowed_count > 0U && !is_greedy && eff_k > 1U && !use_precomputed_top_k;

    const std::uint32_t* const row_disallowed = row_disallowed_token_ids.elements + config.disallowed_offset;
    if (needs_disallowed_cache) {
        init_disallowed_cache(row_disallowed, config.disallowed_count, scratch);
    }

    const std::uint32_t bitmask_words_per_row =
        (logit_row_width + token_ids_per_bitmask_word - 1U) / token_ids_per_bitmask_word;
    const RowContext ctx {
        logit_rows + (static_cast<std::uint64_t>(row_index) * logit_row_width),
        vocabulary_token_bits.elements,
        row_allowed_bitmasks.elements + (static_cast<std::uint64_t>(row_index) * bitmask_words_per_row),
        row_disallowed,
        &scratch.disallowed_ids[0],
        &scratch.disallowed_word_bitmap[0],
        logit_row_width,
        config.disallowed_count,
        initial_excluded_token_id(config),
        (config.flags & flag_has_allowed_bitmask) != 0U,
    };

    finish_sampling_from_pass1(
        ctx, config, pass1, PrecomputedTopKFlag {use_precomputed_top_k}, row_index, scratch, sampled_records);
}
