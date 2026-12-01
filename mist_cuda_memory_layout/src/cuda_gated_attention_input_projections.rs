use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_separate_attention_input_projections::CudaSeparateAttentionInputProjections;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaGatedAttentionInputProjections {
    Fused { weight: CudaDeviceRegion },
    Separate(Box<CudaSeparateAttentionInputProjections<CudaProjectionWeights<2>>>),
}
