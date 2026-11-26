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
    pub fn map_projections(
        self,
        map_projection: &mut impl FnMut(ProjectionLayout) -> ProjectionLayout,
    ) -> Self {
        match self {
            Self::FullAttention(layout) => {
                Self::FullAttention(layout.map_projections(map_projection))
            }
            Self::GatedDeltaNet(layout) => {
                Self::GatedDeltaNet(layout.map_projections(map_projection))
            }
            Self::GatedFullAttention(layout) => {
                Self::GatedFullAttention(layout.map_projections(map_projection))
            }
        }
    }
}
