use crate::full_attention_layout::FullAttentionLayout;
use crate::gated_delta_net_layout::GatedDeltaNetLayout;
use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenMixerLayout {
    FullAttention(FullAttentionLayout),
    GatedDeltaNet(GatedDeltaNetLayout),
    GatedFullAttention(FullAttentionLayout),
}

impl TokenMixerLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        match self {
            Self::FullAttention(layout) | Self::GatedFullAttention(layout) => layout.projections(),
            Self::GatedDeltaNet(layout) => layout.projections(),
        }
    }
}
