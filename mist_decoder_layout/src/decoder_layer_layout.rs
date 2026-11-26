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
