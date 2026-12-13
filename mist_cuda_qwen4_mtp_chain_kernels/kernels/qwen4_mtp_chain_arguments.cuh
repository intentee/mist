#ifndef MIST_QWEN4_MTP_CHAIN_ARGUMENTS_CUH
#define MIST_QWEN4_MTP_CHAIN_ARGUMENTS_CUH

#include <cstdint>

namespace mist::mtp_chain {

constexpr std::uint32_t block_threads = 256U;
constexpr std::uint32_t sampled_record_words = 4U;
constexpr std::uint32_t sampling_config_words = 12U;
constexpr std::uint32_t sampling_config_flags_word_index = 8U;
constexpr std::uint32_t sampling_config_draft_token_word_index = 11U;
constexpr std::uint32_t flag_exclude_draft_token_id = 1U << 3U;
constexpr std::uint32_t status_sampled = 0U;

struct SampledLogitRecordsPtr {
    const std::uint32_t* elements;
};

struct ChainSampledRecordsPtr {
    std::uint32_t* elements;
};

struct SlotHyperStatesPtr {
    const std::uint32_t* elements;
};

struct InputHyperStatesPtr {
    const std::uint32_t* elements;
};

struct OutputHyperStatesPtr {
    std::uint32_t* elements;
};

struct CommittedQsaTailPtr {
    const std::uint32_t* elements;
};

struct ScratchQsaTailPtr {
    std::uint32_t* elements;
};

struct SequencePageTableOffsetsPtr {
    const std::uint32_t* elements;
};

struct MutableSequenceTokenStartsPtr {
    std::uint32_t* elements;
};

struct MutableSequenceTokenCountsPtr {
    std::uint32_t* elements;
};

struct MutableSequencePastLengthsPtr {
    std::uint32_t* elements;
};

struct MutableTokenIdsPtr {
    std::uint32_t* elements;
};

struct MutableTokenPositionsPtr {
    std::uint32_t* elements;
};

struct MutableTokenPageTableOffsetsPtr {
    std::uint32_t* elements;
};

struct MutableReadoutRowIndicesPtr {
    std::uint32_t* elements;
};

struct SingleUseTokenIdsPtr {
    const std::uint32_t* elements;
};

struct MutableSamplingRowConfigsPtr {
    std::uint32_t* elements;
};

struct SlotCount {
    std::uint32_t value;
};

struct DummySlot {
    std::uint32_t value;
};

struct VocabularySize {
    std::uint32_t value;
};

struct HyperRowWords {
    std::uint32_t value;
};

struct InputHyperRowCount {
    std::uint32_t value;
};

struct SlotStrideRows {
    std::uint32_t value;
};

struct OutputHyperRowCount {
    std::uint32_t value;
};

struct QsaTailSlotWords {
    std::uint32_t value;
};

struct ChainStepIndex {
    std::uint32_t value;
};

struct AdvanceForNextStep {
    std::uint32_t value;
};

struct CopyQsaTailFromCommitted {
    std::uint32_t value;
};

}

#endif
