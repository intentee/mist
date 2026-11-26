use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;
use crate::cuda_token_mixer_regions::CudaTokenMixerRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerRegions<
    TKeyValueCache = CudaKeyValueRegions,
    TRecurrentStateCache = CudaRecurrentStateRegions,
> {
    pub input_norm: CudaRmsNormRegions,
    pub token_mixer: CudaTokenMixerRegions<TKeyValueCache, TRecurrentStateCache>,
    pub post_attention_norm: CudaRmsNormRegions,
    pub mlp: CudaMlpRegions,
}
