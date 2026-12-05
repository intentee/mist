use thiserror::Error;

#[derive(Debug, Error)]
pub enum Nvfp4BlockWeightScalesError {
    #[error("{column_count} columns are not whole NVFP4 blocks")]
    ColumnsNotWholeBlocks { column_count: usize },
}
