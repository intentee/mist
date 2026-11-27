use std::num::NonZeroU16;

use mist_decision_clef::clef_head_layout::ClefHeadLayout;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[must_use]
pub const fn tiny_clef_head_layout() -> ClefHeadLayout {
    ClefHeadLayout {
        hidden_dimension: NonZeroU16::MIN.saturating_add(7),
        width: NonZeroU16::MIN.saturating_add(3),
        evidence_routing_layer_count: 2,
        field_decoder_layer_count: 2,
        attention_head_count: NonZeroU16::MIN.saturating_add(1),
        feedforward_width: NonZeroU16::MIN.saturating_add(7),
        layer_norm_epsilon: 1e-5,
        dtype: &Bf16Dtype,
    }
}
