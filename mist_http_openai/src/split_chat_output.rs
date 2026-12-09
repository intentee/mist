use mist_continuous_batching_engine::generated_token::GeneratedToken;

pub struct SplitChatOutput {
    pub reasoning: String,
    pub content: String,
    pub content_tokens: Vec<GeneratedToken>,
    pub tool_call_count: usize,
}
