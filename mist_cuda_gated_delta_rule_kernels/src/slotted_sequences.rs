use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlottedSequences {
    pub token_starts: CudaDeviceRegion,
    pub token_counts: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_count: NonZeroU32,
}
