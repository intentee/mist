use mist_token_sampler::token_logit::TokenLogit;

use crate::token_probability::TokenProbability;

/// Draft token sampled from a speculative proposal distribution together with its normalized support.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftDistributionRow {
    pub draft_token: TokenLogit,
    pub distribution: Vec<TokenProbability>,
}
