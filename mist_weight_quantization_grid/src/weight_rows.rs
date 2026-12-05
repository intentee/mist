use std::num::NonZeroUsize;
use std::slice::ChunksExact;

#[derive(Clone, Debug, PartialEq)]
pub struct WeightRows {
    values: Vec<f32>,
    column_count: NonZeroUsize,
    row_count: NonZeroUsize,
}

impl WeightRows {
    #[must_use]
    pub fn of_whole_rows(values: Vec<f32>, column_count: NonZeroUsize) -> Option<Self> {
        NonZeroUsize::new(values.len() / column_count)
            .filter(|_| values.len().is_multiple_of(column_count.get()))
            .map(|row_count| Self {
                values,
                column_count,
                row_count,
            })
    }

    #[must_use]
    pub const fn column_count(&self) -> NonZeroUsize {
        self.column_count
    }

    #[must_use]
    pub const fn row_count(&self) -> NonZeroUsize {
        self.row_count
    }

    pub fn rows(&self) -> ChunksExact<'_, f32> {
        self.values.chunks_exact(self.column_count.get())
    }

    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::WeightRows;

    #[test]
    fn weights_that_are_not_whole_rows_are_rejected() {
        assert_eq!(
            WeightRows::of_whole_rows(vec![1.0; 3], NonZeroUsize::new(2).unwrap()),
            None
        );
    }

    #[test]
    fn weights_without_a_row_are_rejected() {
        assert_eq!(
            WeightRows::of_whole_rows(Vec::new(), NonZeroUsize::new(2).unwrap()),
            None
        );
    }
}
