use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug)]
pub struct Nvfp4DenseWeight {
    pub packed_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
    pub input_global_scale: CudaDeviceRegion,
    pub accumulator_scale: CudaDeviceRegion,
    pub row_bytes: Nvfp4RowBytes,
}
