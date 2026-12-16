use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::static_bf16_matrix::StaticBf16Matrix;

#[derive(Clone, Copy, Debug)]
pub struct QsaLayerWeights {
    pub in_proj_qkv_indexer: StaticBf16Matrix,
    pub o_proj: StaticBf16Matrix,
    pub q_norm: CudaDeviceRegion,
    pub k_norm: CudaDeviceRegion,
    pub indexer_q_norm: CudaDeviceRegion,
    pub indexer_k_norm: CudaDeviceRegion,
}
