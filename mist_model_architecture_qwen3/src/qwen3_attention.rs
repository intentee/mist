#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3Attention {
    pub query_heads: u64,
    pub key_value_heads: u64,
    pub head_dimension: u64,
    pub rotary_position_embedding_base: f64,
}

impl Qwen3Attention {
    #[must_use]
    pub const fn checked_key_or_value_width(&self) -> Option<u64> {
        self.key_value_heads.checked_mul(self.head_dimension)
    }

    #[must_use]
    pub const fn checked_query_width(&self) -> Option<u64> {
        self.query_heads.checked_mul(self.head_dimension)
    }
}
