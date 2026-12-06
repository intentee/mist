use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaNvfp4ExpertWeightRegions {
    pub packed_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
    pub accumulator_scales: CudaDeviceRegion,
    pub output_column_count: NonZeroU32,
    pub output_columns_per_accumulator_scale: NonZeroU32,
    pub input_row_bytes: Nvfp4RowBytes,
}
