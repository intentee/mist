use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_fp8_e4m3_weight_rows::CudaFp8E4m3WeightRows;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_separate_attention_input_projections::CudaSeparateAttentionInputProjections;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaGatedAttentionInputProjections {
    Bf16Fused { weight: CudaDeviceRegion },
    Fp8E4m3Fused { weight: CudaFp8E4m3WeightRows },
    Separate(Box<CudaSeparateAttentionInputProjections<CudaProjectionWeights<2>>>),
}
