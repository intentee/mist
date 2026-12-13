use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_PLE_MAX_CONV_KERNEL_SIZE;
use crate::constants::QWEN4_PLE_MAX_CONV_STATE_LENGTH;
use crate::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use crate::qwen4_ple_kernels_error::Qwen4PleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CommitPleConvolutionHistory {
    pub conv_input: CudaDeviceRegion,
    pub conv_states: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub accepted_token_counts: CudaDeviceRegion,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
    pub dilation: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub total_token_count: NonZeroU32,
}

impl CommitPleConvolutionHistory {
    pub(crate) fn validate(&self) -> Result<(), Qwen4PleKernelsError> {
        let &Self {
            conv_input,
            conv_states,
            sequence_slots,
            sequence_token_starts,
            accepted_token_counts,
            channel_count,
            kernel_size,
            dilation,
            slot_count,
            sequence_count,
            total_token_count,
        } = self;

        let state_length = kernel_size
            .get()
            .saturating_sub(1)
            .checked_mul(dilation.get());
        let Some(state_length) = state_length.filter(|&length| {
            kernel_size.get() <= QWEN4_PLE_MAX_CONV_KERNEL_SIZE
                && length <= QWEN4_PLE_MAX_CONV_STATE_LENGTH
        }) else {
            return Err(Qwen4PleKernelsError::ConvGeometryUnsupported {
                kernel_size: kernel_size.get(),
                dilation: dilation.get(),
            });
        };

        let token_channel_bytes = checked_region_byte_count(
            &[total_token_count.get(), channel_count.get()],
            size_of::<u16>(),
        );
        let state_bytes = checked_region_byte_count(
            &[slot_count.get(), state_length, channel_count.get()],
            size_of::<u16>(),
        );
        let sequence_meta_bytes =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::CommitConvInput,
                allocation: conv_input,
                required_byte_count: token_channel_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::CommitConvStates,
                allocation: conv_states,
                required_byte_count: state_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::CommitConvSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::CommitConvSequenceTokenStarts,
                allocation: sequence_token_starts,
                required_byte_count: sequence_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::CommitConvAcceptedTokenCounts,
                allocation: accepted_token_counts,
                required_byte_count: sequence_meta_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4PleKernelsError::BufferArgumentRejected)
    }
}
