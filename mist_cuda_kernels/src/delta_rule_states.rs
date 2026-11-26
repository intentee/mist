use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleStates<'allocations> {
    pub states: &'allocations CudaDeviceRegion,
    pub state_slot_count: NonZeroU32,
    pub value_head_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}
