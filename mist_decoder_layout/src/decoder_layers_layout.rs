use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::full_attention_layout::FullAttentionLayout;
use crate::hybrid_layers_layout::HybridLayersLayout;
use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub enum DecoderLayersLayout {
    FullAttention(Vec<DecoderLayerLayout<FullAttentionLayout>>),
    Hybrid(HybridLayersLayout),
}

impl DecoderLayersLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        match self {
            Self::FullAttention(layers) => layers
                .iter()
                .flat_map(DecoderLayerLayout::projections)
                .collect(),
            Self::Hybrid(HybridLayersLayout { layers, .. }) => layers
                .iter()
                .flat_map(DecoderLayerLayout::projections)
                .collect(),
        }
    }
}
