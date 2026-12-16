#include <cstdint>
#include <cstring>

#include <cuda_device_runtime_api.h>

#include "sample_logit_rows_common.cuh"

extern "C" __global__ void __launch_bounds__(mist::logit_sampling::sampling_block_threads)
    sample_logit_rows_split_pass1(
        const float* const logit_rows,
        const mist::logit_sampling::VocabularyTokenBitsPtr vocabulary_token_bits,
        const mist::logit_sampling::RowAllowedBitmasksPtr row_allowed_bitmasks,
        const mist::logit_sampling::RowDisallowedTokenIdsPtr row_disallowed_token_ids,
        const mist::logit_sampling::RowConfigWordsPtr row_config_words,
        const std::uint32_t logit_row_width,
        mist::logit_sampling::Pass1PartialsPtr pass1_partials)
{
    using namespace mist::logit_sampling;

    cudaGridDependencySynchronize();

    __shared__ Pass1SharedScratch scratch;

    const std::uint32_t row_index = blockIdx.x;
    const std::uint32_t split_index = blockIdx.y;
    RowSamplingConfig config {};
    std::memcpy(
        &config,
        row_config_words.elements + (static_cast<std::uint64_t>(row_index) * config_word_count),
        sizeof(config));

    const std::uint32_t* const row_disallowed = row_disallowed_token_ids.elements + config.disallowed_offset;
    init_disallowed_cache(row_disallowed, config.disallowed_count, scratch);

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

    const std::uint32_t total_blocks = (logit_row_width + sampling_block_threads - 1U) / sampling_block_threads;
    const std::uint32_t blocks_per_split = (total_blocks + gridDim.y - 1U) / gridDim.y;
    const std::uint32_t first_token = min(split_index * blocks_per_split * sampling_block_threads, logit_row_width);
    const std::uint32_t end_token = min(first_token + (blocks_per_split * sampling_block_threads), logit_row_width);

    const bool collect_top_k = should_collect_fast_top_k(config);
    const Pass1Accumulator partial =
        pass1_scan_range(ctx, TokenScanRange {first_token, end_token}, Pass1ScanOptions {collect_top_k}, scratch);

    std::uint32_t* const out = pass1_partials.elements +
        (((static_cast<std::uint64_t>(row_index) * gridDim.y) + split_index) * pass1_partial_word_count);
    if (threadIdx.x == 0U) {
        out[0] = partial.has_non_finite;
        out[1] = partial.non_finite_token_id;
        out[2] = partial.allowed_count;
        out[3] = __float_as_uint(partial.best.logit);
        out[4] = partial.best.token_id;
        out[pass1_header_word_count - 1U] = 0U;
    }
    if (collect_top_k && threadIdx.x < fast_top_k_capacity) {
        const Candidate cand = scratch.candidates[threadIdx.x];
        const std::uint32_t base = pass1_header_word_count + (threadIdx.x * words_per_candidate);
        out[base] = __float_as_uint(cand.logit);
        out[base + 1U] = cand.token_id;
    }
}
