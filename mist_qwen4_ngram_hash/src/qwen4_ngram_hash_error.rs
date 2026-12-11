use thiserror::Error;

#[derive(Debug, Error)]
pub enum Qwen4NgramHashError {
    #[error("PLE n-gram buffer `{name}` has length {actual}, expected {expected}")]
    BufferLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("PLE n-gram checkpoint parameters do not match canonical Qwen4-35B-A3B parameters")]
    CanonicalParametersMismatch,
    #[error(
        "PLE n-gram head {head_index} offset {actual} does not match cumulative offset {expected}"
    )]
    HeadOffsetMismatch {
        head_index: usize,
        expected: i64,
        actual: i64,
    },
    #[error("PLE n-gram head {head_index} vocab size {vocab_size} must be positive")]
    NonPositiveHeadVocabSize { head_index: usize, vocab_size: i64 },
    #[error("PLE n-gram multiplier {multiplier_index} value {multiplier} must be positive")]
    NonPositiveMultiplier {
        multiplier_index: usize,
        multiplier: i64,
    },
    #[error("output row buffer length {output_len} does not match token count {token_count}")]
    OutputLengthMismatch {
        token_count: usize,
        output_len: usize,
    },
    #[error(
        "PLE n-gram cumulative vocab size {cumulative_vocab_size} exceeds total table rows {total_row_count}"
    )]
    TableTooSmallForHeads {
        cumulative_vocab_size: u64,
        total_row_count: u64,
    },
}
