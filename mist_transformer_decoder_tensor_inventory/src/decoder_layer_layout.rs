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
