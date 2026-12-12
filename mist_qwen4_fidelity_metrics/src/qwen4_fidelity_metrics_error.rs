use thiserror::Error;

/// Error returned when computing Qwen4 fidelity metrics or bootstrap intervals.
#[derive(Debug, Error, Eq, PartialEq)]
pub enum Qwen4FidelityMetricsError {
    #[error("fidelity observations must not be empty")]
    EmptyObservations,
    #[error("invalid top-k reference distribution: {reason}")]
    InvalidTopKReference { reason: &'static str },
    #[error("reference length {reference_len} does not match served length {served_len}")]
    LengthMismatch {
        reference_len: usize,
        served_len: usize,
    },
    #[error("non-finite logit at index {index}")]
    NonFiniteLogit { index: usize },
    #[error("observation count {count} exceeds u32")]
    ObservationCountExceedsU32 { count: usize },
    #[error("reference token id {token_id} exceeds vocabulary size {vocabulary_size}")]
    ReferenceTokenOutOfVocabulary {
        token_id: u32,
        vocabulary_size: usize,
    },
}
