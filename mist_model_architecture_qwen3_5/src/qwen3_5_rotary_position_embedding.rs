#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3_5RotaryPositionEmbedding {
    pub base: f64,
    pub rotated_dimensions_per_head: u64,
}
