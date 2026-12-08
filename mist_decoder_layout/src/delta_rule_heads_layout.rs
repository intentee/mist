use std::num::NonZeroU32;

use crate::decoder_layout_error::DecoderLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleHeadsLayout {
    pub query_key_head_count: NonZeroU32,
    pub query_key_head_dimension: NonZeroU32,
    pub value_head_count: NonZeroU32,
    pub value_head_dimension: NonZeroU32,
}

impl DeltaRuleHeadsLayout {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::ValueHeadsNotGroupedEvenly`] when the query-key heads do not divide the value heads.
    pub fn evenly_grouped(
        query_key_head_count: NonZeroU32,
        query_key_head_dimension: NonZeroU32,
        value_head_count: NonZeroU32,
        value_head_dimension: NonZeroU32,
    ) -> Result<Self, DecoderLayoutError> {
        value_head_count
            .get()
            .is_multiple_of(query_key_head_count.get())
            .then_some(Self {
                query_key_head_count,
                query_key_head_dimension,
                value_head_count,
                value_head_dimension,
            })
            .ok_or(DecoderLayoutError::ValueHeadsNotGroupedEvenly {
                value_head_count,
                query_key_head_count,
            })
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
