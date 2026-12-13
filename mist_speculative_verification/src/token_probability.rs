use mist_token_sampler::token_logit::TokenLogit;

/// One token in a normalized filtered sampling distribution with its target-space probability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenProbability {
    pub token_logit: TokenLogit,
    pub probability: f64,
}
