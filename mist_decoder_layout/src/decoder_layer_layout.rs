use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;
use crate::token_mixer_layout::TokenMixerLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayerLayout {
    pub input_norm: RmsNormLayout,
    pub token_mixer: TokenMixerLayout,
    pub post_attention_norm: RmsNormLayout,
    pub mlp: SwigluMlpLayout,
}

impl DecoderLayerLayout {
    #[must_use]
    pub fn map_projections(
        self,
        map_projection: &mut impl FnMut(ProjectionLayout) -> ProjectionLayout,
    ) -> Self {
        let Self {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        } = self;

        Self {
            input_norm,
            token_mixer: token_mixer.map_projections(map_projection),
            post_attention_norm,
            mlp: mlp.map_projections(map_projection),
        }
    }
}
