use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct SwigluElements<'allocations> {
    pub gate: &'allocations CudaDeviceRegion,
    pub up: &'allocations CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub output: &'allocations CudaDeviceRegion,
}
