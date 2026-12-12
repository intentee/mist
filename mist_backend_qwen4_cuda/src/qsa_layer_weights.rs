use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct QsaLayerWeights {
    pub q_proj: CudaDeviceRegion,
    pub k_proj: CudaDeviceRegion,
    pub v_proj: CudaDeviceRegion,
    pub o_proj: CudaDeviceRegion,
    pub q_norm: CudaDeviceRegion,
    pub k_norm: CudaDeviceRegion,
    pub indexer_qk_proj: CudaDeviceRegion,
    pub indexer_q_norm: CudaDeviceRegion,
    pub indexer_k_norm: CudaDeviceRegion,
}
