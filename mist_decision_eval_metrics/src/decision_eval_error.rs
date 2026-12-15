use thiserror::Error;

/// Validation failures when computing 9-axis decision evaluation metrics.
#[derive(Debug, Error, Eq, PartialEq)]
pub enum DecisionEvalError {
    #[error("no observations were supplied for decision evaluation")]
    EmptyObservations,
    #[error("observation {index} has invalid option count {option_count} (expected at least 2)")]
    InsufficientOptions { index: usize, option_count: usize },
    #[error("observation {index} confidence must be finite and within [0, 1]")]
    InvalidConfidence { index: usize },
    #[error("observation {index} option_scores must match option count and be finite")]
    InvalidOptionScores { index: usize },
    #[error("observation {index} probability distribution is non-finite or not normalized")]
    InvalidProbabilities { index: usize },
    #[error("observation {index} soft target probabilities are non-finite or not normalized")]
    InvalidSoftTargetProbabilities { index: usize },
    #[error(
        "observation {index} label index {label_index} is out of range for {option_count} options"
    )]
    LabelIndexOutOfRange {
        index: usize,
        label_index: usize,
        option_count: usize,
    },
    #[error(
        "observation {index} soft target length {target_len} does not match option count {option_count}"
    )]
    SoftTargetLengthMismatch {
        index: usize,
        target_len: usize,
        option_count: usize,
    },
    #[error("paired arrays have mismatched lengths ({left_len} vs {right_len})")]
    PairedLengthMismatch { left_len: usize, right_len: usize },
    #[error(
        "paired observation {index} probability vectors have mismatched lengths ({left_len} vs {right_len})"
    )]
    ProbabilityLengthMismatch {
        index: usize,
        left_len: usize,
        right_len: usize,
    },
}
