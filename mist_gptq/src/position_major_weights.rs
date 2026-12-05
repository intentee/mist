use std::num::NonZeroUsize;

#[derive(Clone, Debug, PartialEq)]
pub struct PositionMajorWeights {
    pub(crate) values: Vec<f32>,
    pub(crate) weight_column_count: NonZeroUsize,
    pub(crate) weight_row_count: NonZeroUsize,
}

impl PositionMajorWeights {
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    #[must_use]
    pub const fn weight_column_count(&self) -> NonZeroUsize {
        self.weight_column_count
    }

    #[must_use]
    pub const fn weight_row_count(&self) -> NonZeroUsize {
        self.weight_row_count
    }
}
