use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct RotateHeads<'allocations> {
    pub heads: &'allocations CudaDeviceRegion,
    pub positions: &'allocations CudaDeviceRegion,
    pub inverse_frequencies: &'allocations CudaDeviceRegion,
    pub token_count: NonZeroU32,
    pub head_count: NonZeroU32,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}
