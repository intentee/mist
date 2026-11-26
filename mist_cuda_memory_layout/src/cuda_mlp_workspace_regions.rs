use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaMlpWorkspaceRegions {
    pub gates: CudaDeviceRegion,
    pub ups: CudaDeviceRegion,
    pub activated: CudaDeviceRegion,
}
