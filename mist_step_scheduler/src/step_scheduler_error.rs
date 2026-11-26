use std::num::NonZeroU64;
use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum StepSchedulerError {
    #[error("the step token budget does not fit in memory-sized integers")]
    StepTokenBudgetExceedsUsize(#[source] TryFromIntError),
    #[error(
        "the step token budget of {step_token_budget} tokens is below one KV page of {tokens_per_kv_page} tokens, so a page-aligned prefill could never advance"
    )]
    StepTokenBudgetBelowTokensPerKvPage {
        step_token_budget: NonZeroU64,
        tokens_per_kv_page: NonZeroU64,
    },
    #[error("the KV page size does not fit in memory-sized integers")]
    TokensPerKvPageExceedsUsize(#[source] TryFromIntError),
}
