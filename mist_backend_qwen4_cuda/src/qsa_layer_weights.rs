use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct QsaLayerWeights {
    pub in_proj_qkv_indexer: CudaDeviceRegion,
    pub o_proj: CudaDeviceRegion,
    pub q_norm: CudaDeviceRegion,
    pub k_norm: CudaDeviceRegion,
    pub indexer_q_norm: CudaDeviceRegion,
    pub indexer_k_norm: CudaDeviceRegion,
}
