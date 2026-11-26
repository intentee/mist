use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::key_value_slots::KeyValueSlots;

#[derive(Clone, Copy, Debug)]
pub struct WriteKeyValueSlots<'allocations> {
    pub new_keys: &'allocations CudaDeviceRegion,
    pub new_values: &'allocations CudaDeviceRegion,
    pub token_slots: &'allocations CudaDeviceRegion,
    pub token_count: NonZeroU32,
    pub key_value_slots: KeyValueSlots<'allocations>,
}
