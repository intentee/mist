use serde::Serialize;

use crate::openai_assistant_message::OpenAiAssistantMessage;
use crate::openai_chat_log_probabilities::OpenAiChatLogProbabilities;
use crate::openai_finish_reason::OpenAiFinishReason;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatChoice {
    pub index: usize,
    pub message: OpenAiAssistantMessage,
    pub logprobs: Option<OpenAiChatLogProbabilities>,
    pub finish_reason: OpenAiFinishReason,
}
