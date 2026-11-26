use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct StateSlotSequences<'allocations> {
    pub token_starts: &'allocations CudaDeviceRegion,
    pub token_counts: &'allocations CudaDeviceRegion,
    pub state_slots: &'allocations CudaDeviceRegion,
    pub sequence_count: NonZeroU32,
}
