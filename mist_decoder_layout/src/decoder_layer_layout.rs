use crate::map_tensor_names::MapTensorNames;
use crate::mlp_layout::MlpLayout;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;
use crate::token_mixer_layout::TokenMixerLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayerLayout<TTokenMixer> {
    pub input_norm: RmsNormLayout,
    pub token_mixer: TTokenMixer,
    pub post_attention_norm: RmsNormLayout,
    pub mlp: MlpLayout,
}

impl<TTokenMixer: TokenMixerLayout> DecoderLayerLayout<TTokenMixer> {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        let mut projections = self.token_mixer.projections();

        projections.extend(self.mlp.projections());

        projections
    }
}

impl<TTokenMixer: MapTensorNames> MapTensorNames for DecoderLayerLayout<TTokenMixer> {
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
