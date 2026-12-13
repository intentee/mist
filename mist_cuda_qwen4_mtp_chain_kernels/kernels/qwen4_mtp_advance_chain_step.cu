#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_mtp_chain_arguments.cuh"

namespace {

__device__ inline void copy_u32_slice(
    const std::uint32_t* const source,
    std::uint32_t* const destination,
    const std::uint32_t word_count)
{
    for (std::uint32_t word = threadIdx.x; word < word_count; word += blockDim.x) {
        destination[word] = source[word];
    }
}

__device__ inline void zero_u32_slice(std::uint32_t* const destination, const std::uint32_t word_count)
{
    for (std::uint32_t word = threadIdx.x; word < word_count; word += blockDim.x) {
        destination[word] = 0U;
    }
}

}

extern "C" __global__ void __launch_bounds__(mist::mtp_chain::block_threads) qwen4_mtp_advance_chain_step(
    const mist::mtp_chain::SampledLogitRecordsPtr sampled_logit_records,
    const mist::mtp_chain::ChainSampledRecordsPtr chain_sampled_records,
    const mist::mtp_chain::InputHyperStatesPtr input_hyper_states,
    const mist::mtp_chain::OutputHyperStatesPtr output_hyper_states,
    const mist::mtp_chain::CommittedQsaTailPtr committed_qsa_tail,
    const mist::mtp_chain::ScratchQsaTailPtr scratch_qsa_tail,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::mtp_chain::SequencePageTableOffsetsPtr sequence_page_table_offsets,
    const mist::mtp_chain::MutableSequenceTokenStartsPtr sequence_token_starts,
    const mist::mtp_chain::MutableSequenceTokenCountsPtr sequence_token_counts,
    const mist::mtp_chain::MutableSequencePastLengthsPtr sequence_past_lengths,
    const mist::mtp_chain::MutableTokenIdsPtr token_ids,
    const mist::mtp_chain::MutableTokenPositionsPtr token_positions,
    const mist::mtp_chain::MutableTokenPageTableOffsetsPtr token_page_table_offsets,
    const mist::mtp_chain::MutableReadoutRowIndicesPtr readout_row_indices,
    const mist::mtp_chain::SingleUseTokenIdsPtr single_use_token_ids,
    const mist::mtp_chain::MutableSamplingRowConfigsPtr sampling_row_configs,
    const mist::SequenceCount bucket_sequence_count,
    const mist::mtp_chain::SlotCount slot_count,
    const mist::mtp_chain::DummySlot dummy_slot,
    const mist::mtp_chain::VocabularySize vocabulary_size,
    const mist::mtp_chain::HyperRowWords hyper_row_words,
    const mist::mtp_chain::InputHyperRowCount input_hyper_row_count,
    const mist::mtp_chain::QsaTailSlotWords qsa_tail_slot_words,
    const mist::mtp_chain::ChainStepIndex step_index,
    const mist::mtp_chain::AdvanceForNextStep advance_for_next_step,
    const mist::mtp_chain::CopyQsaTailFromCommitted copy_qsa_tail_from_committed,
    const mist::DependentLaunch dependent_launch)
{
    using namespace mist::mtp_chain;

    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t seq = blockIdx.x;
    if (seq >= bucket_sequence_count.value) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[seq];
    const bool is_real = slot != dummy_slot.value && slot < slot_count.value;
    const std::uint32_t* const rec_src =
        sampled_logit_records.elements + (static_cast<std::uint64_t>(seq) * sampled_record_words);

    if (threadIdx.x < sampled_record_words) {
        const std::uint64_t chain_slot =
            (static_cast<std::uint64_t>(step_index.value) * bucket_sequence_count.value) + seq;
        chain_sampled_records.elements[(chain_slot * sampled_record_words) + threadIdx.x] =
            is_real ? rec_src[threadIdx.x] : 0U;
    }

    if (advance_for_next_step.value == 0U) {
        return;
    }

    const std::uint32_t start = sequence_token_starts.elements[seq];
    const std::uint32_t count = sequence_token_counts.elements[seq];
    const std::uint32_t last_row = start + (count > 0U ? count - 1U : 0U);
    std::uint32_t* const dst_hyper =
        output_hyper_states.elements + (static_cast<std::uint64_t>(seq) * hyper_row_words.value);

    if (is_real && last_row < input_hyper_row_count.value) {
        const std::uint32_t* const src_hyper =
            input_hyper_states.elements + (static_cast<std::uint64_t>(last_row) * hyper_row_words.value);
        copy_u32_slice(src_hyper, dst_hyper, hyper_row_words.value);
    } else {
        zero_u32_slice(dst_hyper, hyper_row_words.value);
    }

    if (copy_qsa_tail_from_committed.value != 0U && is_real) {
        const std::uint64_t tail_offset = static_cast<std::uint64_t>(slot) * qsa_tail_slot_words.value;
        copy_u32_slice(
            committed_qsa_tail.elements + tail_offset,
            scratch_qsa_tail.elements + tail_offset,
            qsa_tail_slot_words.value);
    }

    __syncthreads();

    if (threadIdx.x == 0U) {
        const std::uint32_t sampled_status = rec_src[0];
        const std::uint32_t sampled_token = rec_src[1];
        const bool valid_sampled =
            is_real && sampled_status == status_sampled && sampled_token < vocabulary_size.value;
        const std::uint32_t next_pos = is_real ? (sequence_past_lengths.elements[seq] + count) : 0U;

        token_ids.elements[seq] = valid_sampled ? sampled_token : 0U;
        token_positions.elements[seq] = next_pos;
        token_page_table_offsets.elements[seq] = sequence_page_table_offsets.elements[seq];
        sequence_token_starts.elements[seq] = seq;
        sequence_token_counts.elements[seq] = 1U;
        sequence_past_lengths.elements[seq] = next_pos;
        readout_row_indices.elements[seq] = seq;

        if (valid_sampled && sampled_token == single_use_token_ids.elements[seq]) {
            std::uint32_t* const row_cfg =
                sampling_row_configs.elements + (static_cast<std::uint64_t>(seq) * sampling_config_words);
            row_cfg[sampling_config_flags_word_index] |= flag_exclude_draft_token_id;
            row_cfg[sampling_config_draft_token_word_index] = sampled_token;
        }
    }
}
