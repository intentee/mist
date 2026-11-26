use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleTokenInputs<'allocations> {
    pub queries: &'allocations CudaDeviceRegion,
    pub keys: &'allocations CudaDeviceRegion,
    pub values: &'allocations CudaDeviceRegion,
    pub decay_inputs: &'allocations CudaDeviceRegion,
    pub beta_inputs: &'allocations CudaDeviceRegion,
    pub token_count: NonZeroU32,
}
