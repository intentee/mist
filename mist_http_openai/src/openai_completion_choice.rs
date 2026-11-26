use serde::Serialize;

use crate::openai_completion_log_probabilities::OpenAiCompletionLogProbabilities;
use crate::openai_finish_reason::OpenAiFinishReason;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiCompletionChoice {
    pub index: usize,
    pub text: String,
    pub logprobs: Option<OpenAiCompletionLogProbabilities>,
    pub finish_reason: Option<OpenAiFinishReason>,
}
