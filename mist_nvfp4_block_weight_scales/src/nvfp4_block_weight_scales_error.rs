use thiserror::Error;

#[derive(Debug, Error)]
pub enum Nvfp4BlockWeightScalesError {
    #[error("{column_count} columns are not whole NVFP4 blocks")]
    ColumnsNotWholeBlocks { column_count: usize },
    #[error("{weight_count} weights are not whole rows of {column_count} columns")]
    WeightsNotWholeRows {
        weight_count: usize,
        column_count: usize,
    },
}
