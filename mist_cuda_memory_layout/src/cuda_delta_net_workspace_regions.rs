use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetWorkspaceRegions {
    pub queries: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub convolved_queries: CudaDeviceRegion,
    pub convolved_keys: CudaDeviceRegion,
    pub convolved_values: CudaDeviceRegion,
    pub normalized_queries: CudaDeviceRegion,
    pub normalized_keys: CudaDeviceRegion,
    pub output_gates: CudaDeviceRegion,
    pub beta_inputs: CudaDeviceRegion,
    pub decay_inputs: CudaDeviceRegion,
    pub token_gates: CudaDeviceRegion,
    pub delta_outputs: CudaDeviceRegion,
    pub normalized_outputs: CudaDeviceRegion,
}
