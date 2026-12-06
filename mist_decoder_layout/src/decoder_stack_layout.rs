use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::full_attention_layout::FullAttentionLayout;
use crate::hybrid_stack_layout::HybridStackLayout;
use crate::map_tensor_names::MapTensorNames;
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

    #[must_use]
    pub fn single_layer(&self, layer_index: usize) -> Option<Self> {
        match self {
            Self::FullAttention(layers) => layers
                .get(layer_index)
                .map(|layer| Self::FullAttention(vec![layer.clone()])),
            Self::Hybrid(HybridStackLayout { delta_net, layers }) => {
                layers.get(layer_index).map(|layer| {
                    Self::Hybrid(HybridStackLayout {
                        delta_net: *delta_net,
                        layers: vec![layer.clone()],
                    })
                })
            }
        }
    }
}

impl MapTensorNames for DecoderStackLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::FullAttention(full_attention) => full_attention
                .with_mapped_tensor_names(map)
                .map(Self::FullAttention),
            Self::Hybrid(hybrid) => hybrid.with_mapped_tensor_names(map).map(Self::Hybrid),
        }
    }
}
