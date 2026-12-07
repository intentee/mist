use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaDeltaNetWorkspaceRegions {
    pub queries_keys_values: CudaDeviceRegion,
    pub convolved_queries_keys_values: CudaDeviceRegion,
    pub normalized_queries: CudaDeviceRegion,
    pub normalized_keys: CudaDeviceRegion,
    pub output_gates: CudaDeviceRegion,
    pub token_gate_inputs: CudaDeviceRegion,
    pub token_gates: CudaDeviceRegion,
    pub delta_outputs: CudaDeviceRegion,
    pub normalized_outputs: CudaDeviceRegion,
    pub chunk_residual_weights: CudaDeviceRegion,
    pub chunk_query_coefficients: CudaDeviceRegion,
    pub decays_to_chunk_end: CudaDeviceRegion,
    pub decays_since_chunk_start: CudaDeviceRegion,
}
