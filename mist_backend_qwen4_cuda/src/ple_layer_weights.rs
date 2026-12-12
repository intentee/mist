use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct PleLayerWeights {
    pub conv1d: CudaDeviceRegion,
    pub key_proj: CudaDeviceRegion,
    pub value_proj: CudaDeviceRegion,
    pub norm_conv: CudaDeviceRegion,
    pub norm_key: CudaDeviceRegion,
    pub norm_query: CudaDeviceRegion,
}
