use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::full_attention_layout::FullAttentionLayout;
use crate::hybrid_stack_layout::HybridStackLayout;
use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub enum DecoderStackLayout {
    FullAttention(Vec<DecoderLayerLayout<FullAttentionLayout>>),
    Hybrid(HybridStackLayout),
}

impl DecoderStackLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        match self {
            Self::FullAttention(layers) => layers
                .iter()
                .flat_map(DecoderLayerLayout::projections)
                .collect(),
            Self::Hybrid(HybridStackLayout { layers, .. }) => layers
                .iter()
                .flat_map(DecoderLayerLayout::projections)
                .collect(),
        }
    }
}
