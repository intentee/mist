use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use serde::Deserialize;
use serde_json::Value;

use crate::openai_chat_message::OpenAiChatMessage;
use crate::openai_reasoning_effort::OpenAiReasoningEffort;
use crate::openai_response_format::OpenAiResponseFormat;
use crate::openai_stop_sequences::OpenAiStopSequences;
use crate::openai_stream_options::OpenAiStreamOptions;
use crate::openai_thinking::OpenAiThinking;
use crate::openai_tool::OpenAiTool;
use crate::openai_tool_choice::OpenAiToolChoice;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAiChatMessage>,
    pub max_completion_tokens: Option<NonZeroUsize>,
    pub max_tokens: Option<NonZeroUsize>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<OpenAiStreamOptions>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub response_format: Option<OpenAiResponseFormat>,
    pub thinking: Option<OpenAiThinking>,
    pub reasoning_effort: Option<OpenAiReasoningEffort>,
    pub tools: Option<Vec<OpenAiTool>>,
    pub tool_choice: Option<OpenAiToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub stop: Option<OpenAiStopSequences>,
    pub n: Option<NonZeroUsize>,
    pub store: Option<bool>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub user: Option<String>,
    pub metadata: Option<Value>,
}
