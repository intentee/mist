use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaAttentionWeightRegions {
    pub query: CudaDeviceRegion,
    pub key: CudaDeviceRegion,
    pub value: CudaDeviceRegion,
    pub output: CudaDeviceRegion,
    pub query_norm_scale: CudaDeviceRegion,
    pub key_norm_scale: CudaDeviceRegion,
    pub rotary_inverse_frequencies: CudaDeviceRegion,
}
