use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PairedBf16Projection {
    pub input_rows: CudaDeviceRegion,
    pub weight: CudaDeviceRegion,
    pub output_column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}
