#include <cstdint>
#include <cstring>

#include <cuda_device_runtime_api.h>

#include "sample_logit_rows_common.cuh"

extern "C" __global__ void __launch_bounds__(mist::logit_sampling::sampling_block_threads) sample_logit_rows(
    const float* const logit_rows,
    const mist::logit_sampling::VocabularyTokenBitsPtr vocabulary_token_bits,
    const mist::logit_sampling::RowAllowedBitmasksPtr row_allowed_bitmasks,
    const mist::logit_sampling::RowDisallowedTokenIdsPtr row_disallowed_token_ids,
    const mist::logit_sampling::RowConfigWordsPtr row_config_words,
    const std::uint32_t logit_row_width,
    std::uint32_t* const sampled_records)
{
    using namespace mist::logit_sampling;

    cudaGridDependencySynchronize();

    __shared__ SharedScratch scratch;

    const std::uint32_t row_index = blockIdx.x;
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

    const bool collect_top_k = should_collect_fast_top_k(config);
    const Pass1Accumulator pass1 =
        pass1_scan_range(ctx, TokenScanRange {0U, logit_row_width}, Pass1ScanOptions {collect_top_k}, scratch);
    finish_sampling_from_pass1(
        ctx, config, pass1, PrecomputedTopKFlag {collect_top_k}, row_index, scratch, sampled_records);
}
