use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerRegions<TTokenMixer> {
    pub input_norm: CudaRmsNormRegions,
    pub token_mixer: TTokenMixer,
    pub post_attention_norm: CudaRmsNormRegions,
    pub mlp: CudaMlpRegions,
}
