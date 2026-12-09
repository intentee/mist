use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecurrentStateFragments {
    pub addresses: CudaDeviceRegion,
    pub sequence_slot_count: NonZeroU32,
    pub fragments_per_sequence_slot: NonZeroU32,
    pub first_fragment: u32,
}

impl RecurrentStateFragments {
    pub(crate) fn validate(
        &self,
        fragment_count: u32,
        argument: GatedDeltaRuleBufferArgument,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            addresses,
            sequence_slot_count,
            fragments_per_sequence_slot,
            first_fragment,
        } = self;

        first_fragment
            .checked_add(fragment_count)
            .filter(|&fragment_end| fragment_end <= fragments_per_sequence_slot.get())
            .map(|_| ())
            .ok_or(
                GatedDeltaRuleKernelsError::RecurrentStateFragmentsPastSequenceSlot {
                    first_fragment,
                    fragment_count,
                    fragments_per_sequence_slot,
                },
            )
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument,
                    allocation: addresses,
                    required_byte_count: checked_region_byte_count(
                        &[sequence_slot_count.get(), fragments_per_sequence_slot.get()],
                        size_of::<u64>(),
                    ),
                }
                .ensure_satisfied()
                .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
    }
}

impl WithoutBuffers for RecurrentStateFragments {
    fn without_buffers(self) -> Self {
        Self {
            addresses: self.addresses.without_buffers(),
            ..self
        }
    }
}
