use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::delta_rule_heads_layout::DeltaRuleHeadsLayout;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedDeltaNetLayout {
    pub heads: DeltaRuleHeadsLayout,
    pub convolution_kernel_size: NonZeroU32,
    pub l2_norm_epsilon: f64,
    pub convolution_state_dtype: SafetensorsDtype,
    pub delta_rule_state_dtype: SafetensorsDtype,
}
