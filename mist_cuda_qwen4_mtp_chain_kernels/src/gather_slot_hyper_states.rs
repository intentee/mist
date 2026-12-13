use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_mtp_chain_buffer_argument::Qwen4MtpChainBufferArgument;
use crate::qwen4_mtp_chain_kernels_error::Qwen4MtpChainKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatherSlotHyperStates {
    pub slot_hyper_states: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub output_hyper_states: CudaDeviceRegion,
    pub sequence_count: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub dummy_slot: u32,
    pub slot_stride_rows: NonZeroU32,
    pub hyper_row_u32_words: NonZeroU32,
    pub output_hyper_row_count: NonZeroU32,
}

impl GatherSlotHyperStates {
    pub(crate) fn validate(&self) -> Result<(), Qwen4MtpChainKernelsError> {
        let &Self {
            slot_hyper_states,
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            output_hyper_states,
            sequence_count,
            slot_count,
            slot_stride_rows,
            hyper_row_u32_words,
            output_hyper_row_count,
            ..
        } = self;

        let slot_hyper_bytes = checked_region_byte_count(
            &[
                slot_count.get(),
                slot_stride_rows.get(),
                hyper_row_u32_words.get(),
            ],
            size_of::<u32>(),
        );
        let output_hyper_bytes = checked_region_byte_count(
            &[output_hyper_row_count.get(), hyper_row_u32_words.get()],
            size_of::<u32>(),
        );
        let seq_meta_bytes = checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4MtpChainBufferArgument::GatherSlotHyperStates,
                allocation: slot_hyper_states,
                required_byte_count: slot_hyper_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MtpChainBufferArgument::GatherSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: seq_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MtpChainBufferArgument::GatherSequenceTokenStarts,
                allocation: sequence_token_starts,
                required_byte_count: seq_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MtpChainBufferArgument::GatherSequenceTokenCounts,
                allocation: sequence_token_counts,
                required_byte_count: seq_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MtpChainBufferArgument::GatherOutputHyperStates,
                allocation: output_hyper_states,
                required_byte_count: output_hyper_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4MtpChainKernelsError::BufferArgumentRejected)
    }
}
