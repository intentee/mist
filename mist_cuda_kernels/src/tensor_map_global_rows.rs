use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorMapGlobalRows {
    pub region: CudaDeviceRegion,
    pub row_bytes: NonZeroU32,
}
