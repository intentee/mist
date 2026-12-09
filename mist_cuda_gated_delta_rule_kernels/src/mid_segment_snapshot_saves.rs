use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::mid_segment_snapshot_save_buffer_arguments::MidSegmentSnapshotSaveBufferArguments;
use crate::mid_segment_snapshot_saves_parameter::MidSegmentSnapshotSavesParameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MidSegmentSnapshotSaves {
    pub sequence_snapshot_starts: CudaDeviceRegion,
    pub sequence_snapshot_counts: CudaDeviceRegion,
    pub snapshot_token_counts_in_segment: CudaDeviceRegion,
    pub fragment_addresses: CudaDeviceRegion,
    pub snapshot_capacity: NonZeroU32,
}

impl MidSegmentSnapshotSaves {
    pub(crate) const fn kernel_parameter(&self) -> MidSegmentSnapshotSavesParameter {
        MidSegmentSnapshotSavesParameter {
            sequence_snapshot_starts: self.sequence_snapshot_starts.device_pointer,
            sequence_snapshot_counts: self.sequence_snapshot_counts.device_pointer,
            snapshot_token_counts_in_segment: self.snapshot_token_counts_in_segment.device_pointer,
            fragments: self.fragment_addresses.device_pointer,
            snapshot_capacity: self.snapshot_capacity.get(),
        }
    }

    pub(crate) fn validate(
        &self,
        sequence_count: u32,
        fragments_per_snapshot: NonZeroU32,
        MidSegmentSnapshotSaveBufferArguments {
            sequence_snapshot_starts,
            sequence_snapshot_counts,
            snapshot_token_counts_in_segment,
            fragment_addresses,
        }: MidSegmentSnapshotSaveBufferArguments,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let sequence_byte_count = checked_region_byte_count(&[sequence_count], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: sequence_snapshot_starts,
                allocation: self.sequence_snapshot_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: sequence_snapshot_counts,
                allocation: self.sequence_snapshot_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: snapshot_token_counts_in_segment,
                allocation: self.snapshot_token_counts_in_segment,
                required_byte_count: checked_region_byte_count(
                    &[self.snapshot_capacity.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: fragment_addresses,
                allocation: self.fragment_addresses,
                required_byte_count: checked_region_byte_count(
                    &[self.snapshot_capacity.get(), fragments_per_snapshot.get()],
                    size_of::<u64>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
    }
}

impl WithoutBuffers for MidSegmentSnapshotSaves {
    fn without_buffers(self) -> Self {
        Self {
            sequence_snapshot_starts: self.sequence_snapshot_starts.without_buffers(),
            sequence_snapshot_counts: self.sequence_snapshot_counts.without_buffers(),
            snapshot_token_counts_in_segment: self
                .snapshot_token_counts_in_segment
                .without_buffers(),
            fragment_addresses: self.fragment_addresses.without_buffers(),
            ..self
        }
    }
}
