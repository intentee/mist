use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaNvfp4InputRegions {
    pub packed_code_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
}
