use crate::attention_layout::AttentionLayout;
use crate::decoder_layers_layout::DecoderLayersLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::lm_head_layout::LmHeadLayout;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayout {
    pub embedding: EmbeddingLayout,
    pub attention: AttentionLayout,
    pub layers: DecoderLayersLayout,
    pub final_norm: RmsNormLayout,
    pub lm_head: LmHeadLayout,
}

impl DecoderLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        self.layers.projections()
    }
}
