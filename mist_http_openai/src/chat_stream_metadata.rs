use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;

#[derive(Clone, Copy)]
pub struct ChatStreamMetadata {
    pub created: u64,
    pub log_probability_request: LogProbabilityRequest,
    pub prompt_token_count: usize,
    pub include_stream_usage: bool,
}
