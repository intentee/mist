use crate::batch_dimension_expressions_error::BatchDimensionExpressionsError;

pub trait Counts: Copy {
    /// # Errors
    ///
    /// Returns the [`BatchDimensionExpressionsError`] of the first count above the capacity a launch list was validated at.
    fn ensure_within(self, capacity: Self) -> Result<(), BatchDimensionExpressionsError>;
}
