use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::CONVOLUTION_MAX_KERNEL_SIZE;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::slotted_sequences::SlottedSequences;

const COMMIT_BLOCK_THREADS: u32 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CommitConvolutionHistory {
    pub saved_inputs: CudaDeviceRegion,
    pub sequences: SlottedSequences,
    pub token_count: NonZeroU32,
    pub sequence_slot_count: NonZeroU32,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
    pub recurrent_state_fragment_addresses: CudaDeviceRegion,
    pub fragments_per_sequence_slot: NonZeroU32,
    pub layer_conv_fragments: CudaDeviceRegion,
    pub layer_count: NonZeroU32,
    pub layer_input_stride_elements: u64,
}

impl CommitConvolutionHistory {
    pub(crate) const fn planned_launch(&self) -> PlannedKernelLaunch<GatedDeltaRuleKernel> {
        PlannedKernelLaunch {
            kernel: GatedDeltaRuleKernel::CommitConvolutionHistory,
            shape: GridAndBlockDimensions {
                block_count_x: self.channel_count.get().div_ceil(COMMIT_BLOCK_THREADS),
                block_count_y: self
                    .sequences
                    .sequence_count
                    .get()
                    .saturating_mul(self.layer_count.get()),
                threads_per_block: COMMIT_BLOCK_THREADS,
            },
        }
    }

    pub(crate) fn validate(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let kernel_size = self.kernel_size.get();
        if kernel_size > CONVOLUTION_MAX_KERNEL_SIZE {
            return Err(
                GatedDeltaRuleKernelsError::CommitConvolutionHistoryKernelLongerThanItsMaximum {
                    kernel_size,
                    max_kernel_size: CONVOLUTION_MAX_KERNEL_SIZE,
                },
            );
        }
        let combined_y = self
            .sequences
            .sequence_count
            .get()
            .saturating_mul(self.layer_count.get());
        if combined_y > MAX_GRID_BLOCK_COUNT_Y {
            return Err(
                GatedDeltaRuleKernelsError::CommitConvolutionHistoryBlocksPastGridLimit {
                    block_count_y: combined_y,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            );
        }

        let single_layer_elements =
            u64::from(self.token_count.get()).checked_mul(u64::from(self.channel_count.get()));
        let saved_inputs_bytes = single_layer_elements
            .and_then(|last| {
                u64::from(self.layer_count.get().saturating_sub(1))
                    .checked_mul(self.layer_input_stride_elements)
                    .and_then(|prefix| prefix.checked_add(last))
            })
            .and_then(|elements| usize::try_from(elements).ok())
            .and_then(|elements| elements.checked_mul(size_of::<u16>()));
        let seq_bytes =
            checked_region_byte_count(&[self.sequences.sequence_count.get()], size_of::<u32>());
        let frag_bytes = checked_region_byte_count(
            &[
                self.sequence_slot_count.get(),
                self.fragments_per_sequence_slot.get(),
            ],
            size_of::<u64>(),
        );
        let layer_frag_bytes =
            checked_region_byte_count(&[self.layer_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CommitConvolutionHistorySavedInputs,
                allocation: self.saved_inputs,
                required_byte_count: saved_inputs_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CommitConvolutionHistorySequenceTokenStarts,
                allocation: self.sequences.token_starts,
                required_byte_count: seq_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CommitConvolutionHistorySequenceTokenCounts,
                allocation: self.sequences.token_counts,
                required_byte_count: seq_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CommitConvolutionHistorySequenceSlots,
                allocation: self.sequences.sequence_slots,
                required_byte_count: seq_bytes,
            },
            BufferArgumentRequiredBytes {
                argument:
                    GatedDeltaRuleBufferArgument::CommitConvolutionHistoryStateFragmentAddresses,
                allocation: self.recurrent_state_fragment_addresses,
                required_byte_count: frag_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::CommitConvolutionHistoryLayerConvFragments,
                allocation: self.layer_conv_fragments,
                required_byte_count: layer_frag_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
    }
}
