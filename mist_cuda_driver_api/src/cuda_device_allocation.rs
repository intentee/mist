use std::ops::Deref;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Debug, Eq, PartialEq)]
pub struct CudaDeviceAllocation {
    pub region: CudaDeviceRegion,
}

impl Deref for CudaDeviceAllocation {
    type Target = CudaDeviceRegion;

    fn deref(&self) -> &Self::Target {
        &self.region
    }
}
