use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct ConvolutionStates<'allocations> {
    pub states: &'allocations CudaDeviceRegion,
    pub state_slot_count: NonZeroU32,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
}
