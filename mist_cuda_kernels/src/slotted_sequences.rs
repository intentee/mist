use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlottedSequences<TCount = NonZeroU32> {
    pub token_starts: CudaDeviceRegion,
    pub token_counts: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_count: TCount,
}

impl<TCount: CountExpression> SlottedSequences<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SlottedSequences {
        let Self {
            token_starts,
            token_counts,
            sequence_slots,
            sequence_count,
        } = self;

        SlottedSequences {
            token_starts,
            token_counts,
            sequence_slots,
            sequence_count: sequence_count.resolve(counts),
        }
    }
}

impl<TCount> WithoutBuffers for SlottedSequences<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_starts: self.token_starts.without_buffers(),
            token_counts: self.token_counts.without_buffers(),
            sequence_slots: self.sequence_slots.without_buffers(),
            ..self
        }
    }
}
