use std::num::NonZeroU32;

use crate::delta_rule_heads_layout::DeltaRuleHeadsLayout;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaNetLayout {
    pub heads: DeltaRuleHeadsLayout,
    pub convolution_kernel_size: NonZeroU32,
    pub l2_norm_epsilon: f64,
}
