use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_token_mixer_regions::CudaTokenMixerRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerRegions {
    pub input_norm: CudaRmsNormRegions,
    pub token_mixer: CudaTokenMixerRegions,
    pub post_attention_norm: CudaRmsNormRegions,
    pub mlp: CudaMlpRegions,
}
