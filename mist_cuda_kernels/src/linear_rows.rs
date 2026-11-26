use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct LinearRows<'allocations> {
    pub input_rows: &'allocations CudaDeviceRegion,
    pub weight: &'allocations CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_rows: &'allocations CudaDeviceRegion,
}
