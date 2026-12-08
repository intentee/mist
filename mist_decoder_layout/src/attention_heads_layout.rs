use std::num::NonZeroU32;

use crate::decoder_layout_error::DecoderLayoutError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionHeadsLayout {
    pub query_head_count: NonZeroU32,
    pub key_value_head_count: NonZeroU32,
    pub head_dimension: NonZeroU32,
}

impl AttentionHeadsLayout {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutError::QueryHeadsNotGroupedEvenly`] when the key-value heads do not divide the query heads.
    pub fn evenly_grouped(
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
        head_dimension: NonZeroU32,
    ) -> Result<Self, DecoderLayoutError> {
        query_head_count
            .get()
            .is_multiple_of(key_value_head_count.get())
            .then_some(Self {
                query_head_count,
                key_value_head_count,
                head_dimension,
            })
            .ok_or(DecoderLayoutError::QueryHeadsNotGroupedEvenly {
                query_head_count,
                key_value_head_count,
            })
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
