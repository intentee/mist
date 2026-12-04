use thiserror::Error;

#[derive(Debug, Error)]
pub enum Fp8E4m3ChannelScalesError {
    #[error("{weight_count} weights are not whole rows of {column_count} columns")]
    WeightsNotWholeRows {
        weight_count: usize,
        column_count: usize,
    },
}
