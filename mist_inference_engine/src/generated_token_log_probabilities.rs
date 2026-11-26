use serde::Serialize;

use mist_token_sampler::token_log_probability::TokenLogProbability;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneratedTokenLogProbabilities {
    Omitted,
    Included {
        sampled: TokenLogProbability,
        top: Vec<TokenLogProbability>,
    },
}
