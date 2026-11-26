use crate::full_attention_layout::FullAttentionLayout;
use crate::gated_delta_net_layout::GatedDeltaNetLayout;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenMixerLayout {
    FullAttention(FullAttentionLayout),
    GatedDeltaNet(GatedDeltaNetLayout),
    GatedFullAttention(FullAttentionLayout),
}
