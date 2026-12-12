use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use serde::Deserialize;

use crate::openai_stream_options::OpenAiStreamOptions;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiCompletionRequest {
    pub model: String,
    pub prompt: Vec<u32>,
    pub max_tokens: NonZeroUsize,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<NonZeroU32>,
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<OpenAiStreamOptions>,
    pub logprobs: Option<usize>,
}
