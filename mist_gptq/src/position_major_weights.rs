use std::num::NonZeroUsize;

#[derive(Clone, Debug, PartialEq)]
pub struct PositionMajorWeights {
    pub(crate) values: Vec<f32>,
    pub(crate) column_count: NonZeroUsize,
    pub(crate) row_count: NonZeroUsize,
}

impl PositionMajorWeights {
    #[must_use]
    pub const fn column_count(&self) -> NonZeroUsize {
        self.column_count
    }

    #[must_use]
    pub const fn row_count(&self) -> NonZeroUsize {
        self.row_count
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
