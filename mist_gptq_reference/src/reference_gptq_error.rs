use thiserror::Error;

#[derive(Debug, Error)]
pub enum ReferenceGptqError {
    #[error("row {row}, column {column} lies outside the matrix")]
    ElementOutsideMatrix { row: usize, column: usize },
    #[error("the weight grid holds no weight at row {row}, column {column}")]
    WeightNotQuantizableOnGrid { row: usize, column: usize },
    #[error("the Hessian is not positive definite at column {column} after damping")]
    HessianNotPositiveDefinite { column: usize },
    #[error("position {position} lies outside the columns")]
    PositionOutsideColumns { position: usize },
    #[error("{weight_count} position-major weights hold no whole row of {column_count} columns")]
    WeightsNotWholeRows {
        weight_count: usize,
        column_count: usize,
    },
}
