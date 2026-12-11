use crate::full_attention_layout::FullAttentionLayout;
use crate::gated_delta_net_layout::GatedDeltaNetLayout;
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
