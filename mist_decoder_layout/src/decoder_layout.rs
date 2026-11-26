use crate::attention_layout::AttentionLayout;
use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::lm_head_layout::LmHeadLayout;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayout {
    pub embedding: EmbeddingLayout,
    pub attention: AttentionLayout,
    pub layers: Vec<DecoderLayerLayout>,
    pub final_norm: RmsNormLayout,
    pub lm_head: LmHeadLayout,
}

impl DecoderLayout {
    #[must_use]
    pub fn map_projections(
        self,
        map_projection: &mut impl FnMut(ProjectionLayout) -> ProjectionLayout,
    ) -> Self {
        let Self {
            embedding,
            attention,
            layers,
            final_norm,
            lm_head,
        } = self;

        Self {
            embedding,
            attention,
            layers: layers
                .into_iter()
                .map(|layer| layer.map_projections(map_projection))
                .collect(),
            final_norm,
            lm_head,
        }
    }
}
