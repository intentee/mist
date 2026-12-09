use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5DeltaNetShapes {
    pub query_key_value: ProjectionShape,
    pub output_gate: ProjectionShape,
    pub per_value_head: ProjectionShape,
    pub output: ProjectionShape,
    pub heads: DeltaRuleHeadsLayout,
    pub convolution_kernel_size: NonZeroU32,
}
