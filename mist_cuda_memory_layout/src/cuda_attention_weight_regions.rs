use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaAttentionWeightRegions {
    pub query_key_value_projection_input_quantization: ProjectionInputQuantization,
    pub key: CudaProjectionWeights<1>,
    pub value: CudaProjectionWeights<1>,
    pub output: CudaProjectionWeights<1>,
    pub query_norm_scale: CudaDeviceRegion,
    pub key_norm_scale: CudaDeviceRegion,
}
