use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentChunks<TCount = NonZeroU32> {
    pub chunks: CudaDeviceRegion,
    pub chunk_count: TCount,
}

impl<TCount: CountExpression> SegmentChunks<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SegmentChunks {
        let Self {
            chunks,
            chunk_count,
        } = self;

        SegmentChunks {
            chunks,
            chunk_count: chunk_count.resolve(counts),
        }
    }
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

impl<TCount> WithoutBuffers for SegmentChunks<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            chunks: self.chunks.without_buffers(),
            ..self
        }
    }
}
