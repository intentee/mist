use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FiniteLogitsError {
    #[error("there are no logits to sample from")]
    EmptyLogits,
    #[error("the output constraint allows none of the tokens")]
    NoAllowedTokenId,
    #[error("the logit of the token {token_id} is not finite")]
    NonFiniteLogit { token_id: u32 },
    #[error("there are more logits than 32-bit token ids")]
    VocabularyExceedsU32(#[source] TryFromIntError),
}
