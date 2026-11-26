use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleHeadsLayout {
    pub query_key_head_count: NonZeroU32,
    pub query_key_head_dimension: NonZeroU32,
    pub value_head_count: NonZeroU32,
    pub value_head_dimension: NonZeroU32,
}

impl DeltaRuleHeadsLayout {
    #[must_use]
    pub fn groups_value_heads_evenly(&self) -> bool {
        self.value_head_count.get() % self.query_key_head_count == 0
    }

    #[must_use]
    pub fn query_scale(&self) -> f64 {
        1.0 / f64::from(self.query_key_head_dimension.get()).sqrt()
    }

    #[must_use]
    pub fn value_heads_per_query_key_head(&self) -> u32 {
        self.value_head_count.get() / self.query_key_head_count
    }
}
