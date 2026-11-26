use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct L2NormalizeRows<'allocations> {
    pub input_rows: &'allocations CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub epsilon: f64,
    pub scale: f64,
    pub output_rows: &'allocations CudaDeviceRegion,
}
