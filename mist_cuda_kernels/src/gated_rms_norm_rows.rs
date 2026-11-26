use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct GatedRmsNormRows<'allocations> {
    pub input_rows: &'allocations CudaDeviceRegion,
    pub gate_rows: &'allocations CudaDeviceRegion,
    pub scale: &'allocations CudaDeviceRegion,
    pub epsilon: f64,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub output_rows: &'allocations CudaDeviceRegion,
}
