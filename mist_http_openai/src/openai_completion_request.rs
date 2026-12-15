use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use serde::Deserialize;

use crate::openai_completion_prompt::OpenAiCompletionPrompt;
use crate::openai_stop_sequences::OpenAiStopSequences;
use crate::openai_stream_options::OpenAiStreamOptions;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiCompletionRequest {
    pub model: String,
    pub prompt: OpenAiCompletionPrompt,
    pub max_tokens: Option<NonZeroUsize>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<OpenAiStreamOptions>,
    pub ignore_eos: Option<bool>,
    pub logprobs: Option<usize>,
    pub stop: Option<OpenAiStopSequences>,
    pub n: Option<NonZeroUsize>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub user: Option<String>,
}
