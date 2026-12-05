use thiserror::Error;

#[derive(Debug, Error)]
pub enum GptqError {
    #[error("the Hessian holds {element_count} elements, not the square of {column_count} columns")]
    HessianNotSquareOfColumns {
        element_count: usize,
        column_count: usize,
    },
    #[error("the Hessian element at row {row}, column {column} is not finite")]
    NonFiniteHessianElement { row: usize, column: usize },
    #[error("a position of the permuted Hessian maps to an element outside the Hessian")]
    PermutedHessianElementOutsideHessian,
    #[error("weight {weight_index} is not finite")]
    NonFiniteWeight { weight_index: usize },
    #[error(
        "the weights have {weight_column_count} columns where the Hessian has {hessian_column_count}"
    )]
    WeightColumnsDifferFromHessian {
        weight_column_count: usize,
        hessian_column_count: usize,
    },
}
