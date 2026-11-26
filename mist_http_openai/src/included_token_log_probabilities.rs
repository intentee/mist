use mist_token_sampler::token_log_probability::TokenLogProbability;

pub struct IncludedTokenLogProbabilities<'token> {
    pub token_id: u32,
    pub sampled: &'token TokenLogProbability,
    pub top: &'token [TokenLogProbability],
}
