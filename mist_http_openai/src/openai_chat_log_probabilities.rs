use serde::Serialize;

use crate::openai_chat_token_log_probability::OpenAiChatTokenLogProbability;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatLogProbabilities {
    pub content: Vec<OpenAiChatTokenLogProbability>,
}
