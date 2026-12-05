use std::num::NonZeroUsize;

#[derive(Clone, Debug, PartialEq)]
pub struct ActOrderColumnMajorWeights {
    pub(crate) values: Vec<f32>,
    pub(crate) input_column_count: NonZeroUsize,
    pub(crate) output_row_count: NonZeroUsize,
}

impl ActOrderColumnMajorWeights {
    #[must_use]
    pub const fn input_column_count(&self) -> NonZeroUsize {
        self.input_column_count
    }

    #[must_use]
    pub const fn output_row_count(&self) -> NonZeroUsize {
        self.output_row_count
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
