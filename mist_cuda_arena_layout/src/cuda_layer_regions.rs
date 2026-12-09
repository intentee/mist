use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::cuda_mlp_regions::CudaMlpRegions;
use crate::cuda_rms_norm_regions::CudaRmsNormRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaLayerRegions<TTokenMixer> {
    pub input_norm: CudaRmsNormRegions,
    pub token_mixer: TTokenMixer,
    pub post_attention_norm: CudaRmsNormRegions,
    pub mlp: CudaMlpRegions,
}

impl<TTokenMixer: MapTensorNames> MapTensorNames for CudaLayerRegions<TTokenMixer> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .input_norm
                    .with_mapped_tensor_names(map)
                    .map(|input_norm| Self {
                        input_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .token_mixer
                    .with_mapped_tensor_names(map)
                    .map(|token_mixer| Self {
                        token_mixer,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .post_attention_norm
                    .with_mapped_tensor_names(map)
                    .map(|post_attention_norm| Self {
                        post_attention_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .mlp
                    .with_mapped_tensor_names(map)
                    .map(|mlp| Self { mlp, ..value })
            })
    }
}
