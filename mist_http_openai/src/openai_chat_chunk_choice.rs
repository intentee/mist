use serde::Serialize;

use crate::openai_chat_delta::OpenAiChatDelta;
use crate::openai_chat_log_probabilities::OpenAiChatLogProbabilities;
use crate::openai_finish_reason::OpenAiFinishReason;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatChunkChoice {
    pub index: usize,
    pub delta: OpenAiChatDelta,
    pub logprobs: Option<OpenAiChatLogProbabilities>,
    pub finish_reason: Option<OpenAiFinishReason>,
}
