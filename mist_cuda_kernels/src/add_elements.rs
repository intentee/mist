use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct AddElements<'allocations> {
    pub left: &'allocations CudaDeviceRegion,
    pub right: &'allocations CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub output: &'allocations CudaDeviceRegion,
}
