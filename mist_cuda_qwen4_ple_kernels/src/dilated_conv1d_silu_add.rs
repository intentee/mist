use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_PLE_MAX_CONV_KERNEL_SIZE;
use crate::constants::QWEN4_PLE_MAX_CONV_STATE_LENGTH;
use crate::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use crate::qwen4_ple_kernels_error::Qwen4PleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DilatedConv1dSiluAdd {
    pub conv_input: CudaDeviceRegion,
    pub gated_value: CudaDeviceRegion,
    pub conv_weight: CudaDeviceRegion,
    pub conv_states: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
    pub dilation: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub total_token_count: NonZeroU32,
    pub residual_hidden_states: CudaDeviceRegion,
    pub defer_state_update: bool,
}

impl DilatedConv1dSiluAdd {
    pub(crate) fn validate(&self) -> Result<(), Qwen4PleKernelsError> {
        let &Self {
            conv_input,
            gated_value,
            conv_weight,
            conv_states,
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            channel_count,
            kernel_size,
            dilation,
            slot_count,
            sequence_count,
            total_token_count,
            residual_hidden_states,
            ..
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
        let weight_bytes =
            checked_region_byte_count(&[channel_count.get(), kernel_size.get()], size_of::<u16>());
        let state_bytes = checked_region_byte_count(
            &[slot_count.get(), state_length, channel_count.get()],
            size_of::<u16>(),
        );
        let sequence_meta_bytes =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvInput,
                allocation: conv_input,
                required_byte_count: token_channel_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvGatedValue,
                allocation: gated_value,
                required_byte_count: token_channel_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvWeight,
                allocation: conv_weight,
                required_byte_count: weight_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvStates,
                allocation: conv_states,
                required_byte_count: state_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvSequenceTokenStarts,
                allocation: sequence_token_starts,
                required_byte_count: sequence_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvSequenceTokenCounts,
                allocation: sequence_token_counts,
                required_byte_count: sequence_meta_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DilatedConvResidualHiddenStates,
                allocation: residual_hidden_states,
                required_byte_count: token_channel_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4PleKernelsError::BufferArgumentRejected)
    }
}
