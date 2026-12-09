use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaAttentionWorkspaceRegions {
    pub queries: CudaDeviceRegion,
    pub normalized_queries: CudaDeviceRegion,
    pub gates: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub normalized_keys: CudaDeviceRegion,
    pub rotary_cosines: CudaDeviceRegion,
    pub rotary_sines: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub attended: CudaDeviceRegion,
    pub gated: CudaDeviceRegion,
    pub key_split_partial_weighted_values: CudaDeviceRegion,
    pub key_split_partial_score_maxima: CudaDeviceRegion,
    pub key_split_partial_weight_sums: CudaDeviceRegion,
    pub key_split_fold_counters: CudaDeviceRegion,
}
