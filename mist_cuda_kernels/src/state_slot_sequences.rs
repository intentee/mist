use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;

#[derive(Clone, Copy, Debug)]
pub struct StateSlotSequences<TCount = NonZeroU32> {
    pub token_starts: CudaDeviceRegion,
    pub token_counts: CudaDeviceRegion,
    pub state_slots: CudaDeviceRegion,
    pub sequence_count: TCount,
}

impl<TCount: CountExpression> StateSlotSequences<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> StateSlotSequences {
        let Self {
            token_starts,
            token_counts,
            state_slots,
            sequence_count,
        } = self;

        StateSlotSequences {
            token_starts,
            token_counts,
            state_slots,
            sequence_count: sequence_count.resolve(counts),
        }
    }
}
