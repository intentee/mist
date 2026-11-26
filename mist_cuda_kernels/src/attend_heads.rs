use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::key_value_slots::KeyValueSlots;
use crate::token_key_ranges::TokenKeyRanges;

#[derive(Clone, Copy, Debug)]
pub struct AttendHeads<'allocations> {
    pub queries: &'allocations CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub key_value_slots: KeyValueSlots<'allocations>,
    pub token_key_ranges: TokenKeyRanges<'allocations>,
    pub scale: f64,
    pub output: &'allocations CudaDeviceRegion,
}
