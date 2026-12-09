use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaFp8E4m3InputRegions {
    pub code_rows: CudaDeviceRegion,
    pub token_scales: CudaDeviceRegion,
}
