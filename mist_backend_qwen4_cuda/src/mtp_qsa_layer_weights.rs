use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct MtpQsaLayerWeights {
    pub in_proj_qkv: CudaDeviceRegion,
    pub o_proj: CudaDeviceRegion,
    pub q_norm: CudaDeviceRegion,
    pub k_norm: CudaDeviceRegion,
}
