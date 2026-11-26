use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::lm_head_layout::LmHeadLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayout {
    pub embedding: EmbeddingLayout,
    pub layers: Vec<DecoderLayerLayout>,
    pub final_norm: RmsNormLayout,
    pub lm_head: LmHeadLayout,
}
