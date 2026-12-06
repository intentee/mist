use crate::full_attention_layout::FullAttentionLayout;
use crate::gated_delta_net_layout::GatedDeltaNetLayout;
use crate::map_tensor_names::MapTensorNames;
use crate::projection_layout::ProjectionLayout;
use crate::token_mixer_layout::TokenMixerLayout;

#[derive(Clone, Debug, PartialEq)]
pub enum HybridTokenMixerLayout {
    GatedDeltaNet(GatedDeltaNetLayout),
    GatedFullAttention(FullAttentionLayout),
}

impl TokenMixerLayout for HybridTokenMixerLayout {
    fn projections(&self) -> Vec<&ProjectionLayout> {
        match self {
            Self::GatedDeltaNet(layout) => layout.projections(),
            Self::GatedFullAttention(layout) => layout.projections(),
        }
    }
}

impl MapTensorNames for HybridTokenMixerLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::GatedDeltaNet(gated_delta_net) => gated_delta_net
                .with_mapped_tensor_names(map)
                .map(Self::GatedDeltaNet),
            Self::GatedFullAttention(gated_full_attention) => gated_full_attention
                .with_mapped_tensor_names(map)
                .map(Self::GatedFullAttention),
        }
    }
}
