use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentChunks {
    pub chunks: CudaDeviceRegion,
    pub chunk_count: NonZeroU32,
}

impl SegmentChunks {
    pub(crate) fn ensure_region_holds_chunk_count(
        &self,
        argument: GatedDeltaRuleBufferArgument,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            chunks,
            chunk_count,
        } = self;

        BufferArgumentRequiredBytes {
            argument,
            allocation: chunks,
            required_byte_count: checked_region_byte_count(
                &[chunk_count.get()],
                size_of::<SegmentChunk>(),
            ),
        }
        .ensure_satisfied()
        .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
    }
}
