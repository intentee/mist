use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use serde::Deserialize;

use crate::openai_chat_message::OpenAiChatMessage;
use crate::openai_reasoning_effort::OpenAiReasoningEffort;
use crate::openai_response_format::OpenAiResponseFormat;
use crate::openai_stream_options::OpenAiStreamOptions;
use crate::openai_thinking::OpenAiThinking;
use crate::openai_tool::OpenAiTool;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAiChatMessage>,
    pub max_completion_tokens: NonZeroUsize,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<OpenAiStreamOptions>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub response_format: Option<OpenAiResponseFormat>,
    pub thinking: OpenAiThinking,
    pub reasoning_effort: Option<OpenAiReasoningEffort>,
    pub tools: Option<Vec<OpenAiTool>>,
}
