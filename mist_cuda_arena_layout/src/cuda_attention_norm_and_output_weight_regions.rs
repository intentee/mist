use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaAttentionNormAndOutputWeightRegions {
    pub output: CudaProjectionWeights<1>,
    pub query_norm_scale: CudaDeviceRegion,
    pub key_norm_scale: CudaDeviceRegion,
}
