use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaNvfp4ExpertWeightRegions {
    pub packed_rows: CudaDeviceRegion,
    pub block_scale_rows: CudaDeviceRegion,
    pub global_scales: CudaDeviceRegion,
}
