use thiserror::Error;

/// Error returned when speculative draft verification inputs are structurally inconsistent.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SpeculativeVerificationError {
    #[error("verification row {row_index} has no allowed vocabulary token")]
    NoAllowedTokenId { row_index: usize },
    #[error("verification row {row_index} contained non-finite logit at token {token_id}")]
    NonFiniteLogit { row_index: usize, token_id: u32 },
    #[error(
        "expected {expected_verification_rows} verification rows for {draft_token_count} draft tokens, got {actual_verification_rows}"
    )]
    VerificationRowCountMismatch {
        draft_token_count: usize,
        expected_verification_rows: usize,
        actual_verification_rows: usize,
    },
}
