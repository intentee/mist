use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct ProjectionOutput<'rows> {
    pub output_width: NonZeroU32,
    pub output_rows: &'rows CudaDeviceRegion,
}
