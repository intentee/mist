use crate::arena_array::ArenaArray;
use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_token_mixer_regions::CudaTokenMixerRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerRegions<TCacheArray = ArenaArray> {
    pub input_norm: CudaRmsNormRegions,
    pub token_mixer: CudaTokenMixerRegions<TCacheArray>,
    pub post_attention_norm: CudaRmsNormRegions,
    pub mlp: CudaMlpRegions,
}
