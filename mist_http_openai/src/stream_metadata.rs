use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;

#[derive(Clone, Copy)]
pub struct StreamMetadata {
    pub created_unix_seconds: u64,
    pub log_probability_request: LogProbabilityRequest,
    pub prompt_token_count: usize,
    pub include_usage: bool,
}
