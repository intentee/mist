use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaAttentionWorkspaceRegions {
    pub queries: CudaDeviceRegion,
    pub normalized_queries: CudaDeviceRegion,
    pub gates: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub normalized_keys: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub attended: CudaDeviceRegion,
    pub gated: CudaDeviceRegion,
}
