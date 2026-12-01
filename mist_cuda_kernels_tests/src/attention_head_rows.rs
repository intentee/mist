use std::num::NonZeroU32;

#[derive(Clone, Debug, PartialEq)]
pub struct AttentionHeadRows {
    pub heads: Vec<f32>,
    pub norm_scale: Vec<f32>,
    pub norm_epsilon: f32,
    pub head_count: NonZeroU32,
}
