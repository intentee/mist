use serde::Serialize;

use crate::openai_token_log_probability::OpenAiTokenLogProbability;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatTokenLogProbability {
    #[serde(flatten)]
    pub sampled: OpenAiTokenLogProbability,
    pub top_logprobs: Vec<OpenAiTokenLogProbability>,
}
