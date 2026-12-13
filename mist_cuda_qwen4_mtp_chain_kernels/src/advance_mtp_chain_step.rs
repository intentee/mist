use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::MTP_CHAIN_SAMPLED_RECORD_U32_WORDS;
use crate::constants::MTP_CHAIN_SAMPLING_CONFIG_U32_WORDS;
use crate::qwen4_mtp_chain_buffer_argument::Qwen4MtpChainBufferArgument;
use crate::qwen4_mtp_chain_kernels_error::Qwen4MtpChainKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdvanceMtpChainStep {
    pub sampled_logit_records: CudaDeviceRegion,
    pub chain_sampled_records: CudaDeviceRegion,
    pub input_hyper_states: CudaDeviceRegion,
    pub output_hyper_states: CudaDeviceRegion,
    pub committed_qsa_tail: CudaDeviceRegion,
    pub scratch_qsa_tail: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_page_table_offsets: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_past_lengths: CudaDeviceRegion,
    pub token_ids: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub readout_row_indices: CudaDeviceRegion,
    pub single_use_token_ids: CudaDeviceRegion,
    pub sampling_row_configs: CudaDeviceRegion,
    pub bucket_sequence_count: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub dummy_slot: u32,
    pub vocabulary_size: NonZeroU32,
    pub hyper_row_u32_words: NonZeroU32,
    pub input_hyper_row_count: NonZeroU32,
    pub qsa_tail_slot_u32_words: NonZeroU32,
    pub step_index: u32,
    pub advance_for_next_step: bool,
    pub copy_qsa_tail_from_committed: bool,
}

impl AdvanceMtpChainStep {
    pub(crate) fn validate(&self) -> Result<(), Qwen4MtpChainKernelsError> {
        self.validate_state_buffers()
            .and_then(|()| self.validate_metadata_buffers())
    }

    fn validate_metadata_buffers(&self) -> Result<(), Qwen4MtpChainKernelsError> {
        let bucket = self.bucket_sequence_count.get();
        let bucket_u32_bytes = checked_region_byte_count(&[bucket], size_of::<u32>());
        let sampling_cfg_bytes = checked_region_byte_count(
            &[bucket, MTP_CHAIN_SAMPLING_CONFIG_U32_WORDS],
            size_of::<u32>(),
        );

        [
            (
                Qwen4MtpChainBufferArgument::AdvanceSequenceSlots,
                self.sequence_slots,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSequencePageTableOffsets,
                self.sequence_page_table_offsets,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSequenceTokenStarts,
                self.sequence_token_starts,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSequenceTokenCounts,
                self.sequence_token_counts,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSequencePastLengths,
                self.sequence_past_lengths,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceTokenIds,
                self.token_ids,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceTokenPositions,
                self.token_positions,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceTokenPageTableOffsets,
                self.token_page_table_offsets,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceReadoutRowIndices,
                self.readout_row_indices,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSingleUseTokenIds,
                self.single_use_token_ids,
                bucket_u32_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceSamplingRowConfigs,
                self.sampling_row_configs,
                sampling_cfg_bytes,
            ),
        ]
        .into_iter()
        .try_for_each(|(argument, allocation, required_byte_count)| {
            BufferArgumentRequiredBytes {
                argument,
                allocation,
                required_byte_count,
            }
            .ensure_satisfied()
        })
        .map_err(Qwen4MtpChainKernelsError::BufferArgumentRejected)
    }

    fn validate_state_buffers(&self) -> Result<(), Qwen4MtpChainKernelsError> {
        let bucket = self.bucket_sequence_count.get();
        let sampled_bytes = checked_region_byte_count(
            &[bucket, MTP_CHAIN_SAMPLED_RECORD_U32_WORDS],
            size_of::<u32>(),
        );
        let chain_bytes = self.step_index.checked_add(1).and_then(|steps| {
            checked_region_byte_count(
                &[steps, bucket, MTP_CHAIN_SAMPLED_RECORD_U32_WORDS],
                size_of::<u32>(),
            )
        });
        let input_hyper_bytes = checked_region_byte_count(
            &[
                self.input_hyper_row_count.get(),
                self.hyper_row_u32_words.get(),
            ],
            size_of::<u32>(),
        );
        let output_hyper_bytes =
            checked_region_byte_count(&[bucket, self.hyper_row_u32_words.get()], size_of::<u32>());
        let qsa_tail_bytes = checked_region_byte_count(
            &[self.slot_count.get(), self.qsa_tail_slot_u32_words.get()],
            size_of::<u32>(),
        );

        [
            (
                Qwen4MtpChainBufferArgument::AdvanceSampledLogitRecords,
                self.sampled_logit_records,
                sampled_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceChainSampledRecords,
                self.chain_sampled_records,
                chain_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceInputHyperStates,
                self.input_hyper_states,
                input_hyper_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceOutputHyperStates,
                self.output_hyper_states,
                output_hyper_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceCommittedQsaTail,
                self.committed_qsa_tail,
                qsa_tail_bytes,
            ),
            (
                Qwen4MtpChainBufferArgument::AdvanceScratchQsaTail,
                self.scratch_qsa_tail,
                qsa_tail_bytes,
            ),
        ]
        .into_iter()
        .try_for_each(|(argument, allocation, required_byte_count)| {
            BufferArgumentRequiredBytes {
                argument,
                allocation,
                required_byte_count,
            }
            .ensure_satisfied()
        })
        .map_err(Qwen4MtpChainKernelsError::BufferArgumentRejected)
    }
}
