use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionHeadsLayout {
    pub query_head_count: NonZeroU32,
    pub key_value_head_count: NonZeroU32,
    pub head_dimension: NonZeroU32,
}

impl AttentionHeadsLayout {
    #[must_use]
    pub fn groups_query_heads_evenly(&self) -> bool {
        self.query_head_count.get() % self.key_value_head_count == 0
    }

    #[must_use]
    pub fn query_heads_per_key_value_head(&self) -> u32 {
        self.query_head_count.get() / self.key_value_head_count
    }

    #[must_use]
    pub fn score_scale(&self) -> f64 {
        1.0 / f64::from(self.head_dimension.get()).sqrt()
    }
}
