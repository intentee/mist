use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotaryPositionEmbeddingLayout {
    pub base: f64,
    pub rotated_dimensions_per_head: NonZeroU32,
}
