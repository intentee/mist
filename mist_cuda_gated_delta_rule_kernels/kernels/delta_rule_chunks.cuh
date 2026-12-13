#ifndef MIST_DELTA_RULE_CHUNKS_CUH
#define MIST_DELTA_RULE_CHUNKS_CUH

#include <cstdint>

#include "kernel_arguments.cuh"

namespace mist {

constexpr std::uint32_t tokens_per_delta_rule_chunk = MIST_DELTA_RULE_CHUNK_TOKENS;

struct DeltaRuleSequence {
    std::uint32_t first_token;
    std::uint32_t token_count;
    std::uint32_t sequence_slot;
    std::uint32_t first_token_chunk_row;
};

struct DeltaRuleChunk {
    std::uint32_t first_new_row;
    std::uint32_t row_end;
    std::uint32_t first_new_token;
};

struct DeltaRuleChunkCoefficients {
    float* residual_weights;
    float* query_coefficients;
    float* decays_to_chunk_end;
    float* decays_since_chunk_start;
};

struct DeltaRuleChunkCoefficientInputs {
    const float* residual_weights;
    const float* query_coefficients;
    const float* decays_to_chunk_end;
    const float* decays_since_chunk_start;
};

struct DeltaRuleOpenChunkRows {
    float* residuals;
    float* log_decays_since_chunk_start;
    float* residual_weights;
};

__device__ inline DeltaRuleSequence delta_rule_sequence(
    const SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const SequenceSlots<const std::uint32_t> sequence_slots,
    const TokenPositions<const std::uint32_t> token_positions,
    const TokenCount token_count,
    const SequenceSlotCount sequence_slot_count,
    const std::uint32_t sequence)
{
    const std::uint32_t first_token = sequence_token_starts.elements[sequence];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[sequence];
    const std::uint32_t sequence_slot = sequence_slots.elements[sequence];

    if (sequence_slot >= sequence_slot_count.value || first_token >= token_count.value || sequence_token_count == 0 ||
        sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    const std::uint32_t first_token_chunk_row = token_positions.elements[first_token] % tokens_per_delta_rule_chunk;
    const std::uint64_t chunk_rows_end = static_cast<std::uint64_t>(first_token_chunk_row) + sequence_token_count;

    if (first_token_chunk_row != 0 && chunk_rows_end > tokens_per_delta_rule_chunk &&
        chunk_rows_end % tokens_per_delta_rule_chunk != 0) {
        __trap();
    }

    return DeltaRuleSequence {
        first_token,
        sequence_token_count,
        sequence_slot,
        first_token_chunk_row,
    };
}

/// A sequence of a round in which every sequence has one new token, which never crosses a chunk boundary.
__device__ inline DeltaRuleSequence delta_rule_sequence_of_one_new_token(
    const SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const SequenceSlots<const std::uint32_t> sequence_slots,
    const TokenPositions<const std::uint32_t> token_positions,
    const TokenCount token_count,
    const SequenceSlotCount sequence_slot_count,
    const std::uint32_t sequence)
{
    const std::uint32_t first_token = sequence_token_starts.elements[sequence];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[sequence];
    const std::uint32_t sequence_slot = sequence_slots.elements[sequence];

    if (sequence_slot >= sequence_slot_count.value || first_token >= token_count.value || sequence_token_count != 1) {
        __trap();
    }

    return DeltaRuleSequence {
        first_token,
        sequence_token_count,
        sequence_slot,
        token_positions.elements[first_token] % tokens_per_delta_rule_chunk,
    };
}

/// A deferred speculative-verify sequence of up to one chunk's tokens, allowed to cross a single chunk boundary within one block.
__device__ inline DeltaRuleSequence delta_rule_sequence_deferred(
    const SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const SequenceSlots<const std::uint32_t> sequence_slots,
    const TokenPositions<const std::uint32_t> token_positions,
    const TokenCount token_count,
    const SequenceSlotCount sequence_slot_count,
    const std::uint32_t sequence)
{
    const std::uint32_t first_token = sequence_token_starts.elements[sequence];
    const std::uint32_t sequence_token_count = sequence_token_counts.elements[sequence];
    const std::uint32_t sequence_slot = sequence_slots.elements[sequence];

    if (sequence_slot >= sequence_slot_count.value || first_token >= token_count.value || sequence_token_count == 0 ||
        sequence_token_count > tokens_per_delta_rule_chunk || sequence_token_count > token_count.value - first_token) {
        __trap();
    }

    return DeltaRuleSequence {
        first_token,
        sequence_token_count,
        sequence_slot,
        token_positions.elements[first_token] % tokens_per_delta_rule_chunk,
    };
}

__device__ inline std::uint32_t delta_rule_chunk_count(const DeltaRuleSequence& sequence)
{
    return (sequence.first_token_chunk_row + sequence.token_count + tokens_per_delta_rule_chunk - 1) / tokens_per_delta_rule_chunk;
}

/// Chunk `chunk` of a sequence: its new rows are a nonempty range inside the chunk, which every staged row index relies on.
__device__ inline DeltaRuleChunk delta_rule_chunk(const DeltaRuleSequence& sequence, const std::uint32_t chunk)
{
    const std::uint32_t first_new_row = chunk == 0 ? sequence.first_token_chunk_row : 0;
    const std::uint32_t tokens_before_chunk = chunk == 0 ? 0 : (chunk * tokens_per_delta_rule_chunk) - sequence.first_token_chunk_row;
    const std::uint32_t remaining_tokens = sequence.token_count - tokens_before_chunk;
    const DeltaRuleChunk checked_chunk {
        first_new_row,
        remaining_tokens < tokens_per_delta_rule_chunk - first_new_row ? first_new_row + remaining_tokens : tokens_per_delta_rule_chunk,
        sequence.first_token + tokens_before_chunk,
    };

    if (checked_chunk.first_new_row >= checked_chunk.row_end || checked_chunk.row_end > tokens_per_delta_rule_chunk) {
        __trap();
    }

    return checked_chunk;
}

__device__ inline std::uint32_t delta_rule_chunks_completed_by(const DeltaRuleSequence& sequence, const std::uint32_t token_count_in_segment)
{
    const std::uint32_t chunk_rows_end = sequence.first_token_chunk_row + token_count_in_segment;

    if (token_count_in_segment == 0 || token_count_in_segment >= sequence.token_count || chunk_rows_end % tokens_per_delta_rule_chunk != 0) {
        __trap();
    }

    return chunk_rows_end / tokens_per_delta_rule_chunk;
}

__device__ inline bool delta_rule_chunk_completes(const DeltaRuleChunk& chunk)
{
    return chunk.row_end == tokens_per_delta_rule_chunk;
}

__device__ inline DeltaRuleOpenChunkRows delta_rule_open_chunk_rows(float* const fragment, const ValueDimension value_dimension)
{
    const std::uint64_t residual_elements = static_cast<std::uint64_t>(tokens_per_delta_rule_chunk) * value_dimension.value;

    return DeltaRuleOpenChunkRows {
        fragment,
        fragment + residual_elements,
        fragment + residual_elements + tokens_per_delta_rule_chunk,
    };
}

}

#endif
