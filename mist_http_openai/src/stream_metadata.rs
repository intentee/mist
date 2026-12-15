#[derive(Clone, Copy)]
pub struct StreamMetadata {
    pub created_unix_seconds: u64,
    pub include_log_probabilities: bool,
    pub prompt_token_count: usize,
    pub include_usage: bool,
}
