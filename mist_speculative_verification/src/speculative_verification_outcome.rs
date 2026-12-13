use mist_token_sampler::token_logit::TokenLogit;

/// Accepted draft count and final confirmed token sequence emitted by one verification step.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeculativeVerificationOutcome {
    pub accepted_draft_count: usize,
    pub emitted_tokens: Vec<TokenLogit>,
}
